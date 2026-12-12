"""Only privileged engineering rollouts. No image rendering or estimator learning."""
from collections import Counter
import hashlib
import math
import numpy as np
from scipy.spatial.transform import Rotation
from contact_probe import rt, n, vn, mj, arm_interp, oracle_only, rev
from p4_fixed_door import IK
from mech_plan import REF, LOAD, TASKS, STREAM, check

def fingerprint(draw):
    return rt.key([draw['side'],draw['goal'],draw['perturbation']])

def template(nav, task):
    root = vn.sensors.OLD/f'B/full/{int(np.argmax(nav.tag)):04}/episode'
    keys = [rt.sha(root/name) for name in ('qpos.npy','high9_applied.npy','judge_phase.npy')]
    check(keys[:2]==REF[task], 'template mismatch')
    q = np.load(root/'qpos.npy',allow_pickle=False)
    check(len(q)>=len(nav.ref)==len(nav.phases) and np.isfinite(q).all(), 'template length')
    return q,keys

def check_world(w):
    m = w.m
    h = m.joint('door_single_hinge')
    i = h.dofadr.item()
    check(h.id not in m.actuator_trnid[:,0] and m.jnt_stiffness[h.id]==0
          and m.dof_frictionloss[i]==.1 and m.dof_damping[i]==.3, 'passive hinge')
    check(m.opt.timestep==.002 and m.nu==23 and len(n.PHASES)==12 and w.j.steps==0, 'native')
    for name,x in dict(grasp_error_m=.005, grip_net_force_limit_n=6.,position_tol_m=.02,
                      heading_tol_deg=2.,angle_tolerance_deg=2.,travel_m=.3).items():
        check(w.cfg[name]==x, name)
    return i

def preflight():
    check(rt.source()=='c1d3351b59ea55b14e01d37d569c40f1f4812d3fbbcf39da977ed39015b45dcd','MM10 code')
    check(rt.sha('learning/multimodal/judge.py')=='5f1ffe057bdec9ba1f7ac36a8517a00f502d1eea2eb1dfd95ad197712b1ac4f3','judge')
    known = {fingerprint(s) for split in ('train','engineering','diagnostic','dev') for s in n.draws(split)}
    for path in (n.OLD/'splits/train.json',rt.OLD9.parent/'iros-door-transfer-20261212-01a2680e/scenes.json'):
        known.update(fingerprint(s) for s in rt.read(path))
    all_draws = [n.scene(STREAM,i) for i in range(32)]
    templates = {}
    for i,draw in enumerate(all_draws):
        task = draw['side']+str(draw['goal'])
        check(task==TASKS[i%4] and fingerprint(draw) not in known, 'old or duplicate scene')
        known.add(fingerprint(draw))
        if i>=4:
            continue
        w = n.World(rt.OLD9,draw)
        nav = None
        try:
            n.enable(w,.003)
            n.clock_only(w)
            nav = vn.Feedback(w,dict(group='strict',oracle=True))
            _,templates[task] = template(nav,task)
            ix = check_world(w)
            for f in LOAD.values():
                w.m.dof_frictionloss[ix] = f
                check(w.m.dof_frictionloss[ix]==f, 'hinge intervention')
        finally:
            if nav: nav.close()
            w.close()
    return dict(base=rev,mm10=rt.source(), models=rt.read(rt.OLD9/'lock.json')['models'],
                draws=all_draws,templates=templates,physics_steps=0)

def body(q):
    return Rotation.from_quat(np.roll(q[3:7],-1)).as_matrix(),q[:3].copy()

def run_case(job,plan,directory):
    draw = plan['native']['draws'][job['i']]
    check(draw==n.scene(STREAM,job['i']), 'scene drift')
    w = n.World(rt.OLD9,draw)
    nav = None
    try:
        n.enable(w,.003)
        n.clock_only(w)
        hinge = check_world(w)
        check(job['friction_Nm']==LOAD[job['load']], 'load mismatch')
        w.m.dof_frictionloss[hinge] = job['friction_Nm']
        nav = vn.Feedback(w,dict(group='strict',oracle=True))
        nav.estimate = oracle_only.__get__(nav)
        qref,keys = template(nav,job['task'])
        check(keys==plan['native']['templates'][job['task']], 'template drift')
        return simulate(job,w,nav,qref,hinge,draw,directory)
    finally:
        if nav: nav.close()
        w.close()

def simulate(job,w,nav,qref,hinge,draw,directory):
    j = w.j
    fixed,park,yaw = j.station.copy(),j.parking.copy(),j.yaw
    pose = np.asarray(job['pose'])
    delta = np.r_[pose[:2]*.001,0.]
    first = delta*min(1.,.006/max(np.linalg.norm(delta),1e-9))
    bias = np.asarray(job['alignment_bias'])
    rot_bias = Rotation.from_euler('z',bias[2],degrees=True).as_matrix()
    offset_bias = np.r_[bias[:2]*.001,0.]
    initial = hashlib.sha256(w.d.qpos.tobytes()+w.d.qvel.tobytes()).hexdigest()
    mp = w.writer.mapping
    off,sc = mp.offset[16:22],mp.scale[16:22]
    data,ik = mj.MjData(w.m),IK(w.m)
    paid,signals,interp = Counter(),[],[False]
    meter0 = j.observe
    def meter(d,q,v,*a,**kw):
        phase = j.i
        out = meter0(d,q,v,*a,**kw)
        z = j.last
        heading = math.atan2(j.rotation[3],j.rotation[0])-yaw
        signals.append((z['net_door_n'],z['tcp_handle_m'],z['station_error_m'],z['hinge_deg'],
                        phase,z['jaw_m'],int(z['both']),z['heading_error_deg'],
                        (q[0]-fixed[0])*1000,(q[1]-fixed[1])*1000,math.degrees(heading),v[hinge],
                        d.qfrc_passive[hinge],d.qfrc_constraint[hinge]))
        return out
    j.observe = meter
    engage = sw = station = last = move = None
    offset = np.zeros(6)
    fade_start = int(np.flatnonzero(nav.phases>=8)[0])
    o = w.observe()
    with arm_interp(w,interp):
        while not o['done']:
            check(w.tick<9702,'unexpected decision budget')
            c = nav.obs.cursor
            phase = int(nav.phases[c])
            nav.group = 'servo' if phase>=10 else 'strict'
            if nav.obs.armed and phase>=4 and sw is None:
                sw = w.tick
                interp[0] = True
            current = o
            if pose.any() and phase<10:
                # Never change the plant, original E1/E2 station, or final parking target.
                if move is None and nav.route.since>=15:
                    move = w.tick
                    nav.route = vn.bridge.Gate()
                tmp = o['oracle'].copy()
                b2,_ = body(w.d.qpos)
                tmp[:2] += ((delta if move is not None else first)@b2)[:2]
                if move is not None and pose[2]:
                    a = np.arctan2(tmp[2],tmp[3])+np.deg2rad(pose[2])
                    tmp[2:4] = [np.sin(a),np.cos(a)]
                current = dict(o,oracle=tmp)
            cmd = nav.control(current)[0].copy()
            if nav.obs.armed and phase<2:
                c = nav.obs.switch
                phase = int(nav.phases[c])
            qcmd = off+sc*cmd[2:8]
            if nav.obs.armed and 2<=phase<=9:
                b1,x1 = body(qref[c])
                b2,x2 = body(w.d.qpos)
                bhat = rot_bias@b2 if bias[2] else b2
                transform = (bhat.T@b1,bhat.T@(x1-(x2+offset_bias)))
                if station is None:
                    station,engage = transform,w.tick
                D,t = station if job['arm']=='FX' else transform
                data.qpos[:] = qref[c]
                data.qpos[ik.q] = qcmd
                mj.mj_kinematics(w.m,data)
                pnom = b1.T@(data.site_xpos[ik.site]-x1)
                tnom = b1.T@data.site_xmat[ik.site].reshape(3,3)
                alpha = min(1.,(w.tick-engage+1)/40)
                if phase>=8:
                    alpha = max(0.,1.-(c-fade_start+1)/80)
                if alpha>0:
                    ik.d.qpos[:] = w.d.qpos
                    seed = qcmd if job['arm']=='RZ' else qcmd+offset
                    q2,pe,ae = ik.solve(x2+b2@(D@pnom+t),b2@D@tnom,seed,iterations=10)
                    if pe<.002 and ae<.03:
                        offset = q2-qcmd
                    else:
                        paid['ikfail'] += 1
                    paid['offsetclip'] += int(np.max(abs(offset))>.08)
                    nxt = qcmd+np.clip(alpha*offset,-.08,.08)
                    if last is not None:
                        paid['rateclip'] += int(np.max(abs(nxt-last))>.028)
                        nxt = last+np.clip(nxt-last,-.028,.028)
                    cmd[2:8] = (nxt-off)/sc
            cmd = np.clip(cmd,-n.SCALE,n.SCALE)
            last = off+sc*cmd[2:8]
            o = n.record_step(w,o,cmd,'student',paid)
            if w.tick%250==0:
                rt.write(directory/'progress.json',dict(steps=j.steps,decisions=w.tick,at=rt.now()))
    check(np.array_equal(j.station,fixed) and np.array_equal(j.parking,park) and j.yaw==yaw, 'judge drift')
    check(len(signals)==paid['steps']==j.steps and w.tick==paid['paid'], 'meter mismatch')
    check(w.m.dof_frictionloss[hinge]==job['friction_Nm'],'force drift')
    f = np.asarray(signals)
    arr = w.writer.arrays
    before = w.tick if engage is None else engage
    prefix = hashlib.sha256()
    for x in (np.asarray(arr['qpos'])[:before+1],np.asarray(arr['qvel'])[:before+1],
              np.asarray(arr['high9_requested'])[:before],f[:before*10,:4]):
        prefix.update(x.tobytes())
    with rt.atomic(directory/'trace.npz') as fp:
        np.savez_compressed(fp,wave=f.astype('f'),request=arr['high9_requested'],applied=arr['high9_applied'])
    def pose_at(e):
        if len(j.events)<e:
            return None
        point = f[j.events[e-1]['end_step']-1,8:11]
        return dict(actual_mm_deg=point.tolist(),request_error_mm=float(np.linalg.norm(point[:2]-pose[:2])),
                    yaw_error_deg=float(point[2]-pose[2]))
    def part(t):
        if not len(t):
            return None
        return dict(steps=len(t),peak_N=float(t[:,0].max()),tcp_max_mm=float(t[:,1].max()*1000),
                    both_ms=int(2*t[:,6].sum()),impulse_Ns=float(.002*t[:,0].sum()),
                    max_angle_deg=float(t[:,3].max()),peak_hinge_rad_s=float(abs(t[:,11]).max()))
    load = f[(f[:,4]==4)|(f[:,4]==5)]
    return dict(**job,scene=draw['id'],fingerprint=fingerprint(draw),init_sha=initial,
                prefix=prefix.hexdigest(),wave_sha=hashlib.sha256(f[:,:4].tobytes()).hexdigest(),
                trace=rt.sha(directory/'trace.npz'),fixed_station_m=fixed.tolist(),fixed_park_m=park.tolist(),
                privileged=True,onboard=False,frames=0,steps=j.steps,decisions=w.tick,counts=dict(paid),
                move_tick=move,arm_tick=engage,interp_tick=sw,revocations=nav.revoked,
                at_E2=pose_at(2),at_E4=pose_at(4),at_E6=pose_at(6),events=j.i,full=bool(j.passed),
                failure=(j.failure or {}).get('reason'),first_failure=j.failure,events_log=j.events,
                overall=part(f),opening=part(load),above_6N_ms=int(2*(f[:,0]>6).sum()),
                post_E4_failure=bool(j.i>=4 and not j.passed),parking_error_mm=float(j.last['parking_error_m']*1000))
