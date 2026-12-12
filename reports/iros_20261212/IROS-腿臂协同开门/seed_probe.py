"""Operator intervention: transport offline nominal tool target to the actual base.
Privileged diagnostic; current and template base only. The live judge is used for independent scoring.
RZ updates the reference each tick, initializes IK at that tick nominal command, and keeps the original fallback on rejected solves.
All arms: strict through the template, same original servo parking and interpolation after template-open.
"""
from contact_probe import *
from p4_fixed_door import IK
from scipy.spatial.transform import Rotation
def body(q):
    return Rotation.from_quat(np.roll(q[3:7],-1)).as_matrix(),q[:3].copy()
def runarm(i,variant):
    if variant=='SVI':return do(i,variant)
    t0=time.monotonic()
    rootout=Path(__file__).resolve().parent
    assert variant=='RZ' and 0<=i<128
    assert rt.source()=='c1d3351b59ea55b14e01d37d569c40f1f4812d3fbbcf39da977ed39015b45dcd'
    draw=n.scene('iros-20261212-01a2680e-transfer-r1',i)
    j=dict(i=i,name=f'new-{i:03}',oracle=True,group='strict',bound=9702)
    scene_sha=hashlib.sha256(json.dumps(draw,sort_keys=True).encode()).hexdigest()
    assert json.loads((rootout/'scenes.json').read_text())[i]==draw
    w=n.World(rt.OLD9,draw);n.enable(w,.003);n.clock_only(w)
    nav=vn.Feedback(w,j);nav.estimate=oracle_only.__get__(nav)
    root=vn.sensors.OLD/f"B/full/{np.argmax(nav.tag):04}/episode"
    qref=np.load(root/'qpos.npy',allow_pickle=False)
    mp=w.writer.mapping;off=mp.offset[16:22];sc=mp.scale[16:22]
    data=mj.MjData(w.m);ik=IK(w.m)
    initial=w.d.qpos.copy()
    paid=Counter();origmeter=w.j.observe;signals=[];station=None;interp=[False];sw=None;offset=np.zeros(6);last=None
    def meter(*a,**kw):
        phase=w.j.i;v=origmeter(*a,**kw);z=w.j.last
        signals.append([z['net_door_n'],z['tcp_handle_m'],z['station_error_m'],z['hinge_deg'],phase,z['jaw_m'],int(z['both']),z['heading_error_deg']])
        return v
    w.j.observe=meter
    records=[];prev_request=None;engage=None;debug=[]
    try:
        o=w.observe()
        with arm_interp(w,interp):
            while not o['done']:
                assert paid['paid']<j['bound']
                c=nav.obs.cursor;phase=int(nav.phases[c])
                nav.group='servo' if phase>=10 else 'strict'
                if nav.obs.armed and phase>=4 and sw is None:sw=w.tick;interp[0]=True
                cmd,e,ok=nav.control(o);cmd=cmd.copy()
                # Strict control reads the current template index; on the first armed tick it jumps to switch.
                if nav.obs.armed and phase<2:c=nav.obs.switch;phase=int(nav.phases[c])
                qcmd=off+sc*cmd[2:8]
                if nav.obs.armed and 2<=phase<=9:
                    b1,x1=body(qref[c]);b2,x2=body(w.d.qpos)
                    if station is None:
                        station=(b2.T@b1,b2.T@(x1-x2));engage=w.tick
                    correction=station if variant=='FX' else (b2.T@b1,b2.T@(x1-x2))
                    D,d=correction
                    # Pose of the reference commanded TCP in nominal base coordinates.
                    data.qpos[:]=qref[c];data.qpos[ik.q]=qcmd;mj.mj_kinematics(w.m,data)
                    pnom=b1.T@(data.site_xpos[ik.site]-x1)
                    tnom=b1.T@data.site_xmat[ik.site].reshape(3,3)
                    alpha=min(1.,(w.tick-engage+1)/40)
                    if phase>=8:alpha=max(0.,1.-(c-int(np.flatnonzero(nav.phases>=8)[0])+1)/80)
                    if variant!='FN' and alpha>0:
                        ik.d.qpos[:]=w.d.qpos
                        tgt=x2+b2@(D@pnom+d);rot=b2@D@tnom
                        q2,pe,ae=ik.solve(tgt,rot,qcmd,iterations=10)
                        if pe<.002 and ae<.03:offset=q2-qcmd
                        else:paid['ikfail']+=1
                        # Reduce command discontinuity at engagement and withdrawal; clip correction to 80 mrad.
                        delta=np.clip(alpha*offset,-.08,.08) if variant!='RC' else np.zeros(6)
                        if np.max(np.abs(offset))>.08:paid['offsetclip']+=1
                        nxt=qcmd+delta
                        if last is not None:
                            if np.max(abs(nxt-last))>.028:paid['rateclip']+=1
                            nxt=last+np.clip(nxt-last,-.028,.028)
                        cmd[2:8]=(nxt-off)/sc
                    records.append([w.tick,phase,np.linalg.norm(d),Rotation.from_matrix(D).magnitude(),np.max(abs(offset))])
                cmd=np.clip(cmd,-n.SCALE,n.SCALE)
                last=off+sc*cmd[2:8]
                if w.tick%10==0:debug.append([w.tick,phase,*w.d.qpos[:3],*cmd])
                o=n.record_step(w,o,cmd,'student',paid)
        f=np.array(signals);x=np.array(records)
        until=10*(engage if engage is not None else paid['paid'])
        prefix=hashlib.sha256()
        ticks=engage if engage is not None else paid['paid']
        arr=w.writer.arrays
        for xx in [np.asarray(arr['qpos'])[:ticks+1],np.asarray(arr['qvel'])[:ticks+1],np.asarray(arr['high9_requested'])[:ticks],f[:until,:4]]:
            prefix.update(xx.tobytes())
        tail=rootout/'traces'/(str(i)+'-'+variant+'.npz')
        assert not tail.exists()
        with tail.open('xb') as dst:np.savez_compressed(dst,signals=f.astype('f'),qpos=np.asarray(arr['qpos']),qvel=np.asarray(arr['qvel']),applied=np.asarray(arr['high9_applied']),correction=np.array(records))
        tsha=rt.sha(tail)
        def part(sel):
            if not np.any(sel):return None
            t=f[sel]
            return dict(n=len(t),peak=float(t[:,0].max()),over6_ms=2*int((t[:,0]>6.).sum()),both_ms=2*int(t[:,6].sum()),max_tcp=float(t[:,1].max()*1000),peak_angle=float(t[:,3].max()))
        y=dict(i=i,variant=variant,task=draw['side']+str(draw['goal']),scene=draw['id'],events=w.j.i,full=w.j.passed,steps=paid['steps'],decisions=paid['paid'],
          parent=scene_sha,prefix=prefix.hexdigest(),trace_sha256=tsha,init_sha=hashlib.sha256(initial.tobytes()).hexdigest(),reference_sha=rt.sha(root/'qpos.npy'),ref_actions=rt.sha(root/'high9_applied.npy'),pending_pair_verification=True,
          failure=(w.j.failure or {}).get('reason'),first_failure=w.j.failure,end_tcp_mm=float(1e3*f[-1,1]),end_force=float(f[-1,0]),
          switch_tick=sw,engage=engage,peak=float(f[:,0].max()),above6ms=2*int((f[:,0]>6.).sum()),max_angle=float(f[:,3].max()),details=dict(paid),
          wave_sha=hashlib.sha256(f[:,:4].tobytes()).hexdigest(),events_log=w.j.events,rv=rev,opening=part((f[:,4]==4)|(f[:,4]==5)),pre=part(f[:,4]<4),
          station_entry=x[0].tolist() if x.size else None,station_max=x.max(0).tolist() if x.size else None,elapsed=time.monotonic()-t0)
        print(json.dumps(y,allow_nan=False,default=lambda x:x.item()),flush=True)
    finally:w.close();nav.close()
if __name__=='__main__':
    for pair in sys.argv[1:]:
        i,v=pair.split(':');runarm(int(i),v)

