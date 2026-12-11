"""Native MM10 adapters. Keep the 500 Hz judge and 50 Hz high-level executor unchanged."""
from .runtime10 import *
from . import learning10 as learn
from scripts.mm09 import native as n,common as c,student as st
from scripts.mm08.control import feature,enable
from scripts.mm08.physical import restore,clock_only,World,frozen
from unittest.mock import patch
from contextlib import ExitStack
import numpy as np,mujoco as mj,torch,math
def save_np(p,**a):
    with atomic(p) as f:np.savez_compressed(f,**a)
def snapshot(j):
    if j.get('src'):
        p=locked(j['src'],'s%02d.zst'%j['stage'])
    elif j.get('stage',0):
        p=c.locked(('entry' if j.get('split')=='dev' else 'clean')+f"-{j['i']:04}",'s%02d.zst'%j['stage'])
    else:return None
    s=n.unpack(p.read_bytes())
    assert s['judge']['i']==j['stage'] and s['draw']['draw_index']==j['i'] and not s['judge']['failure']
    return s
def scene(j):
    i=j['i'];split=j.get('split','train')
    if split in ('train','accept','engineering','dev','percept','diagnostic'):return c.draws(split)[i]
    if split=='b0-confirm':
        info=read(R/'seals/frozen-b0.json')
        assert info['identity']==j['freeze'] and j['system'] in ('T','H') and 0<=i<512
    assert split in ('b0-confirm','mm10-stress','b1-confirm','b2dev','rl-dev','rl-full','temporary')
    draw=c.scene('m10-'+split,i)
    if split=='mm10-stress':
        cell=j['cell'];rng=np.random.default_rng([101,i]);z=draw['perturbation']
        if cell==0:z.update(dx=float(rng.uniform(-.08,.08)),dy=float(rng.uniform(-.08,.08)))
        if cell==1:z['yaw']=float(rng.uniform(-8,8))
        if cell in (6,7):draw['light']*=(.7 if cell==6 else 1.3)
    return draw
def bank(j,d):
    entries=[]
    for stage in range(1,12):
        s=snapshot(j|dict(stage=stage));i=j['i']
        assert s['draw']['split']=='train' and len(s['mm09']['prefix'])==s['world']['tick']
        entries.append(dict(stage=stage,source=f'clean-{i:04}',draw=s['draw']['id'],tick=s['world']['tick'],
            sha256=sha(c.locked(f'clean-{i:04}',f's{stage:02}.zst')),inherit=s['judge']['i']))
    write(d/'snapshots.json',entries)
    return dict(outcome='pass',snapshots=len(entries),source='verified MM09 reuse',draw=entries[0]['draw'])
def lab(j,d,cost):
    kind=j['kind'];i=j['i']
    if kind=='accept_collect':
        params=dict(name=j['name'],i=i,mode='clean',split='accept',stages=[2,3],collect=True,end=4,bound=j['bound'])
    elif kind=='force_source':
        params=dict(name=j['name'],i=i,mode='hybrid',split='engineering',stages=[3],end=4,bound=j['bound'],actor_sha=sha(c.NAV))
    elif kind=='rl_source':
        params=dict(name=j['name'],i=i,mode='clean',split='rl-dev',stages=[2,4],end=5,bound=j['bound'])
    elif kind=='b2source':
        params=dict(name=j['name'],i=i,mode='clean',split='b2dev',stages=[2],end=3,bound=j['bound'])
    else:raise ValueError(kind)
    with patch.object(n,'unit',lambda p:(scene(j|dict(split=params['split'])),None)):
        r=n.run(params,d,cost)
    return r|dict(outcome='pass' if all((d/f's{p:02}.zst').exists() for p in params['stages']) else 'fail')
def physics_id(w,o):
    return np.r_[w.d.qpos,w.d.qvel,w.d.qacc_warmstart,w.actual.request,w.actual.integral,w.actual.stance_yaw,o['prev'],o['image_t'],o['time']]
def hist(j,d,cost):
    i=j['i'];s=snapshot(j);a=j['mode'];mod=j['model'];mpath=c.locked(mod,'deploy.pt')
    w=World(OLD9,s['draw']);enable(w,.003);clock_only(w)
    try:
        student=st.Policy(dict(model=mod,actor_sha=sha(mpath)))
        seq=st.Phase();p=s['mm09']['prefix'];mp=w.writer.mapping
        if a==0:
            # Replay the actual stored teacher prefix without a restore; advance the policy at every boundary.
            o=w.observe()
            for index,applied in enumerate(s['arrays']['high9_requested']):
                x=st.privileged(feature(w,o),seq,w.job['goal'])
                assert np.max(abs(x-p[index]))<=1e-6
                student.act(x,mp)
                o=n.record_step(w,o,applied,'teacher',cost)
            assert w.tick==s['world']['tick']
        else:
            o=restore(w,s);seq.__dict__.update(s['mm09']['seq'])
            if a==1:student.warm(p)
            if a==2:
                for x in p:student.act(x,mp)
        history=[physics_id(w,o)];acts=[];phases=[];initial=cost['paid']
        hidden=student.hidden.detach().numpy().ravel() if student.hidden is not None else np.zeros(0)
        buf=np.asarray(student.buf)
        for step in range(200):
            if o['done']:break
            x=st.privileged(feature(w,o),seq,w.job['goal'])
            cmd=student.act(x,mp);acts.append(cmd);phases.append([seq.stage,w.j.i])
            o=n.record_step(w,o,cmd,'student',cost);history.append(physics_id(w,o))
        assert len(acts)>0
        save_np(d/'replay.npz',state=np.asarray(history),action=acts,phase=phases,hidden=hidden,buf=buf)
        errors={};ok=True
        if a:
            with np.load(locked(j['ref'],'replay.npz')) as src:
                for k,z in [('state',np.asarray(history)),('action',np.asarray(acts)),('phase',np.asarray(phases))]:
                    t=min(len(z),len(src[k]))
                    errors[k]=[float(np.max(abs(z[:min(t,u)]-src[k][:min(t,u)]))) for u in [1,50,100,200]]
                    ok &= len(z)==len(src[k]) and max(errors[k])<=1e-7
                if a==2:
                    ok &= all(np.array_equal(z,src[k]) for k,z in [('hidden',hidden),('buf',buf)])
        return dict(outcome='pass' if ok else 'fail',i=i,mode=a,model=mod,prefix_paid=initial,post=len(acts),deltas=errors,source='recorded actual high9 prefix',first=acts[0],events=w.j.i,inherited=2,draw=s['draw']['id'])
    finally:w.close()
def instrument(w,mode,trace):
    orig=mj.mj_step;mp=w.writer.mapping;ids=mp.actuator_ids;prev=None;fixed=None;count=0
    if mode in (4,5):
        w.m.opt.iterations=200;w.m.opt.tolerance=1e-12
    if mode in (6,7):w.m.dof_frictionloss[w.j.hinge.dofadr.item()]*=.5
    def step(m,data,*a,**kw):
        nonlocal prev,fixed,count
        if data is not w.d:return orig(m,data,*a,**kw)
        sub=count%10;count+=1
        bias=data.qfrc_bias[mp.dof]*mp.bias_gain
        target=data.ctrl[ids]-bias;command=target.copy();raw=target[16:22].copy()
        if prev is None:prev=raw
        if w.j.i==4:
            if fixed is None:fixed=prev.copy()
            if mode in (1,5,7):command[16:22]=prev+(raw-prev)*(sub+1)/10
            elif mode==2:command[16:22]=fixed
            elif mode==3 and sub<5:command[16:22]=prev
            if mode in (1,2,3,5,7):data.ctrl[ids[16:22]]=command[16:22]+bias[16:22]
        d0=raw-prev
        if sub==9:prev=raw
        q=data.qpos[mp.q[16:22]].copy();v=data.qvel[mp.dof[16:22]].copy()
        arm=w.teacher.arm
        result=orig(m,data,*a,**kw)
        if trace is not None:
            ni=int(data.solver_niter[0]);last=min(max(0,ni-1),len(data.solver)-1)
            contacts=[]
            for ic in range(data.ncon):
                f=np.empty(6);mj.mj_contactForce(m,data,ic,f)
                contacts.append([int(data.contact[ic].geom1),int(data.contact[ic].geom2),*f[:3]])
            trace['pairs'].extend(contacts)
            trace['rows'].append(np.r_[count,sub,w.j.i,command,bias,q,v,data.actuator_force[ids],data.qpos[arm.hinge_q],
               data.qvel[w.j.hinge.dofadr.item()],data.ncon,data.nefc,ni,data.solver[last].gradient if ni else 0.,
               data.solver[last].improvement if ni else 0.,data.warning.number.sum(),raw,d0,command[16:22]-q,
               arm.raw_angle_deg,arm.angle_deg,arm.ik_position_error,arm.ik_rotation_error,len(trace['pairs'])])
        return result
    return patch.object(mj,'mj_step',step)
def matched_policy(w,k,prefix):
    from collections import deque
    pkg=st.check(locked(k,'deploy.pt'))[1];model,_=st.check(locked(k,'deploy.pt'))
    length=128 if pkg['variant']=='V2' else 16
    buf=deque(prefix[-length:],maxlen=length)
    @torch.no_grad()
    def act(x):
        buf.append(x)
        while len(buf)<length:buf.appendleft(buf[0])
        a=torch.from_numpy(((np.asarray(buf)-pkg['mean'])/pkg['std']).clip(-10,10).astype('f'))[None]
        return model(a)[0][0].numpy()*st.SCALE
    return act
def simulate(j,d,cost):
    kind=j['kind'];i=j['i']
    if kind=='snapshots':return bank(j,d)
    if kind in ('accept_collect','force_source','rl_source','b2source'):return lab(j,d,cost)
    if kind=='history':return hist(j,d,cost)
    if kind in ('capture','b1'):
        from .vision10 import run
        return run(j,d,cost)
    s=snapshot(j);draw=s['draw'] if s else scene(j)
    camera=bool(j.get('estimated'));w=World(OLD9,draw);enable(w,.003)
    if not camera:clock_only(w)
    observer=None
    try:
        seq=st.Phase();prefix=[];rng=np.random.default_rng([1901,i,j.get('stage',0)])
        if s:
            o=restore(w,s);seq.__dict__.update(s['mm09']['seq']);prefix=s['mm09']['prefix']
        else:o=w.observe()
        assert w.m.opt.timestep==.002 and len(n.PHASES)==12
        origin=w.j.i;tick=w.tick;mp=w.writer.mapping;off=mp.offset[16:22];sc=mp.scale[16:22]
        student=None;pilot=None;matched=None
        if j.get('model'):
            if kind=='matched_eval':matched=matched_policy(w,j['model'],prefix)
            else:
                student=learn.Student(j['model'],w)
                if camera:
                    from .vision10 import Feedback
                    observer=Feedback(w,j)
                    if s:observer.reconstruct(s,student)
                else:student.warm(prefix)
        if j.get('system')=='H':
            pilot,h=frozen({},None,w);assert h==sha(c.NAV)
        if j.get('trial','nominal')!='nominal' and draw['side']=='pull':
            bridge.pull_control(j['trial'],enable)(w,.003)
        if j.get('cell') in (2,3):w.m.dof_frictionloss[w.j.hinge.dofadr.item()]*=(.8 if j['cell']==2 else 1.2)
        waves=[];baseobs=w.j.observe
        def meter(*a,**kw):
            val=baseobs(*a,**kw);v=w.j.last
            waves.append([v['net_door_n'],v['tcp_handle_m'],v['station_error_m'],v['hinge_deg'],int(v['both']),v['continuous_ready_s'],*val.finger_normal])
            return val
        w.j.observe=meter
        trace={'pairs':[],'rows':[]} if kind=='force' else None
        xs=[];ys=[];valid=[];ph=[];src=[];data=[];delta=[];errors=[];fallback=0
        cond=j.get('condition',0);stg=j.get('stage',0)
        if cond:
            cal=np.load(c.locked('cal-'+str(stg),'calibration.npz'));cov=cal['cov'][i%4,stg]
            assert cal['counts'][i%4,stg]>=2
        end=j.get('end',12);repair=j.get('repair',0);fork=j.get('fork',5)
        with ExitStack() as stack:
            if trace is not None or j.get('mode',0):stack.enter_context(instrument(w,j.get('mode',0),trace))
            while not o['done'] and w.j.i<end and cost['paid']<j['bound']:
                k=cost['paid'];phase=w.j.i
                x=st.privileged(feature(w,o),seq,draw['goal']);teacher=o['expert'].copy()
                cmd=teacher.copy();who=0;detail=[0.,0.,0.]
                if pilot and phase<2:cmd=pilot(o);who=1
                if kind=='codec':
                    z=learn.encode(j['head'],teacher,x,off,sc,draw['side'])
                    cmd,detail=learn.decode(j['head'],z,x,learn.raw_e(x),mp,draw['side'])
                if matched:cmd=matched(x);who=1
                if student:
                    e,ok=observer.estimate(o) if observer else (None,True)
                    cmd,obs,detail=student.act(o,e,ok);who=1
                    if j.get('arm') or j.get('intervention')=='arm':cmd[2:]=teacher[2:];who=2
                    if j.get('intervention')=='hold':cmd[:2]=0.;who=2
                    if j.get('intervention')=='base':cmd[:2]=teacher[:2];who=2
                    if j.get('intervention')=='phase':
                        if phase==2:student.seq.stage=2
                        who=2
                    if kind=='dagger' and fork<=k<fork+repair:cmd=teacher.copy();who=3
                if cond and 2<=k<7:
                    noise=rng.multivariate_normal(np.zeros(9),cov,check_valid='raise')
                    if j.get('smaller'):noise*=.25
                    if cond==1:
                        axis=2+int(np.argmax(abs(noise[2:8])))
                        cmd[axis]+=.5*noise[axis]
                    else:cmd[2:8]+=noise[2:8]
                    who=4
                cmd=np.clip(cmd,-st.SCALE,st.SCALE);delta.append(float(np.max(abs(cmd-teacher))))
                if kind in ('suffix','dagger'):
                    xs.append(x);ys.append(teacher);ph.append(phase)
                    valid.append(bool(o['high9_valid']) and not bool(w.teacher.failure))
                    src.append(who)
                request=cmd.copy();age=o['time']-o['image_t']
                o=n.record_step(w,o,cmd,'teacher' if who in (0,3) else 'student',cost)
                applied=w.writer.arrays['high9_applied'][-1]
                if kind=='codec':
                    f=learn.fk(draw['side'])
                    pos,t=f.pose(off+sc*teacher[2:8]);p2,t2=f.pose(off+sc*applied[2:8])
                    errors.append([np.linalg.norm(pos-p2),np.linalg.norm(t-t2),abs(applied[8]-teacher[8]),np.max(abs(applied-request)),np.linalg.norm(o['p'][16:22]-(off+sc*applied[2:8])),*detail])
                data.append(np.r_[w.tick,phase,seq.stage,student.seq.stage if student else -1,age,who,teacher,request,applied,detail])
                fallback+=int(detail[0]>.002)
                if cost['paid']%128==0:emit(d/'progress.json',paid=cost['paid'],steps=cost['steps'],phase=w.j.i)
        wave=np.asarray(waves);assert len(wave)==cost['steps']>0
        failure=(w.j.failure or {}).get('reason')
        capped=cost['paid']==j['bound'] and not o['done'] and w.j.i<end
        if capped and kind in ('b0','eval','matched_eval','b2'):raise ValueError('full panel cap was not an original termination')
        if trace is not None:
            assert len(trace['rows'])==len(wave)
            save_np(d/'force.npz',substep=trace['rows'],pairs=trace['pairs'],wave=wave)
        arrays=w.writer.arrays
        save_np(d/'motion.npz',qpos=np.asarray(arrays['qpos'])[tick:],qvel=np.asarray(arrays['qvel'])[tick:],trace=data,wave=wave)
        added=w.j.i-origin;success=w.j.i>=end and not w.j.failure
        metrics=dict(i=i,events=w.j.i,added=added,inherited=origin,draw=draw['id'],task=draw['side']+str(draw['goal']),split=draw['split'],
           terminal=bool(o['done']),truncated=capped,first_failure=w.j.failure,failure=failure,new_reach=origin<3<=w.j.i,
           new_grip=origin<4<=w.j.i,full_from_start=bool(tick==0 and w.j.passed),force_peak=float(wave[:,0].max()),
           nearest_tcp_m=float(wave[:,1].min()),station_min=float(wave[:,2].min()),dwell5_ms=int((wave[:,1]<=.005).sum())*2,
           angle_deg=float(wave[-1,3]),grip_ms=int(wave[:,4].sum())*2,assisted=bool(j.get('arm') or j.get('intervention') or repair or pilot),
           actor_sha=row(j['model'])['actor_sha'] if j.get('model') else None,ik_fallback=fallback,
           event_log=w.j.events[origin:],outcome='pass' if success else 'fail')
        if kind=='force':
            xx=np.asarray(trace['rows']);opening=xx[:,2]==4
            if opening.any():
                force=wave[opening,0];angle=wave[opening,3]
                metrics.update(peak_phase=int(xx[opening,1][np.argmax(force)]),impulse=float(force.sum()*.002),
                   rms=float(np.sqrt(np.mean(force**2))),at_angle={str(a):float(force[angle<=a].max()) if np.any(angle<=a) and np.any(angle>=a) else None for a in [.1,.2,.5,1.,2.]},
                   max_angle=float(angle.max()),outcome='pass' if angle.max()>=1. and not failure else 'fail')
        if kind=='codec':
            err=np.max(errors,0);save_np(d/'codec.npz',errors=errors)
            metrics.update(max_errors=err,outcome='pass' if err[0]<=.002 and err[1]<=.03 and err[2]<1e-6 else 'fail')
        if kind in ('suffix','dagger'):
            valid=np.asarray(valid,bool)
            if failure:valid[-5:]=False
            if cond and max(delta)<=1e-7:valid[:]=False
            if kind=='dagger':
                # Query the shadow teacher at visited states. Only queried expert targets, never a student command.
                valid&=np.asarray(src)!=4
                if repair and not np.any(np.asarray(src)==3):valid[:]=False
            save_np(d/'data.npz',x=xs,A=ys,phase=ph,valid=valid,offset=off,scale=sc,queried=np.ones(len(xs),bool),source=src)
            metrics.update(valid=int(valid.sum()),condition=cond,max_perturbation=max(delta),teacher_ticks=src.count(3),return_ticks=max(0,len(src)-fork-repair),
                  outcome='pass' if valid.sum()>=8 and not failure else 'fail')
        return metrics
    finally:
        if observer:observer.close()
        w.close()
