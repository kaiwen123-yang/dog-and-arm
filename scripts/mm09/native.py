"""Original native World only. Step hooks observe the unchanged 2 ms verdict."""
import numpy as np, mujoco as mj, torch, pickle
from collections import deque,Counter
from scripts.mm09.common import *
from scripts.mm09.student import Phase,privileged,Policy,SCALE
from scripts.mm08.control import enable,feature,geom,encode_local,Rotation
from scripts.mm08.physical import World,clock_only,restore,frozen
from scripts.mm08.panel import history,decode,load
from scripts.multimodal.mm05_snapshot_codec import compress,decompress
from learning.multimodal.judge import PHASES

def capture(w,seq,xs,rng,actor=None):
    snap=w.snapshot()
    snap['shadow']['state']['stable_geometry']=getattr(w.teacher,'stable_geometry',0.)
    snap['mm09']=dict(seq=vars(seq).copy(),prefix=np.asarray(xs,'f'),rng=rng.bit_generator.state,actor=actor)
    return compress(pickle.dumps(snap,protocol=5))
def unpack(content):
    return pickle.loads(decompress(content))
def unit(j):
    mode=j['mode'];i=j['i']
    if mode=='old':
        p=OLD/f"advance/models/{j['family']}/{j['seed']}/u131072.pt"
        assert sha(p)==j['actor_sha']
        root=OLD/f"cases/g3dev-{i-128:03}"
        h=sha(root/'settled.pkl.zst')
        original=OLD/f"cases/G3-dev-{j['family']}-{j['seed']}-u131072-{sha(p)[:12]}-{i:04}"
        assert h==read(original/'spec.json')['snapshot_sha']
        s=unpack((root/'settled.pkl.zst').read_bytes())
        assert s['judge']['i']==2 and s['draw']['split']=='dev'
        return s['draw'],s
    if j.get('src'):
        snap=unpack(locked(j['src'],j.get('snap','s02.zst')).read_bytes())
        assert snap['draw']==draws(j['split'])[i] and not snap['judge']['failure']
        return snap['draw'],snap
    return draws(j['split'])[i],None
def codec(w,o,clean,head,g,rot):
    mp=w.writer.mapping;sc=mp.scale[16:22];off=mp.offset[16:22];q=(o['p'][16:22]-off)/sc
    y=clean.copy();sat=np.zeros(6,bool)
    if head in ('B','Bcmd'):
        if head=='Bcmd' and w.tick:q=o['prev'][16:22]
        y[2:8],sat=encode_local(q,y[2:8],sc)
        if head=='B':y=decode(w,o,y,'B-local')
        else:
            from scripts.mm08.control import local
            y[2:8]=local(q,y[2:8],sc)
    elif head=='T':
        a=w.teacher.arm;d=w.teacher.scratch;t=mj.MjData(w.m)
        t.qpos[:]=d.qpos;t.qpos[a.ik.q]=off+sc*clean[2:8];mj.mj_kinematics(w.m,t)
        tcp=a.grasp_id
        delta=rot.T@(t.site_xpos[tcp]-d.site_xpos[tcp])
        dr=rot.T@t.site_xmat[tcp].reshape(3,3)@d.site_xmat[tcp].reshape(3,3).T@rot
        z=np.r_[delta/.01,Rotation.from_matrix(dr).as_rotvec()/.05]
        sat=abs(z)>1;y[2:8]=np.clip(z,-1,1);y=decode(w,o,y,'T-IK')
    return y,sat
def old_action(w,o,model,pkg,buf,x):
    buf.append(x[:111])
    while len(buf)<16:buf.appendleft(x[:111])
    with torch.inference_mode():
        z=model(torch.from_numpy(np.clip((np.stack(buf)-pkg['mean'])/pkg['std'],-10,10).astype('f'))[None])[0].numpy()*pkg['scale']
    return decode(w,o,z,pkg['family'])
def record_step(w,o,cmd,source,cost):
    pre=w.j.steps
    try:return w.step(cmd,source=source)
    finally:
        cost['paid']+=1;cost['steps']+=w.j.steps-pre
def verify_at(content,ref,cost):
    s=unpack(content);w=World(R,s['draw']);clock_only(w);enable(w,.003)
    try:
        o=restore(w,s)
        delta=[]
        for cmd,pos,phase,force in ref:
            e=max(abs(o['expert']-cmd));o=record_step(w,o,o['expert'],'teacher',cost)
            delta.append([e,max(abs(w.d.qpos-pos)),abs(w.j.i-phase),abs(w.j.last['net_door_n']-force)])
        err=np.max(delta,0)
        if np.max(err)>1e-7:raise ValueError('fork state divergence '+repr(err))
        return dict(dwell=s['shadow']['state']['stable_geometry'],n=len(ref),error=err.tolist())
    finally:w.close()
def run(j,d,cost):
    mode=j['mode'];i=j['i'];draw,s=unit(j);job=j['name']
    camera=mode in ('vision','measure','engine','distill','visual','capture')
    if draw['split'].startswith('check'):
        gate=read(R/'seals'/draw['split'])
        assert j['permit']==key(gate) and j['actor_sha'] in gate['actors'] and i in gate['indices']
    assert draw['split'] not in ('final','test','confirmation')
    w=World(R,draw);nav=None
    try:
        enable(w,.003)
        if not camera:clock_only(w)
        o=restore(w,s) if s else w.observe()
        judge=w.j;origin=w.tick;initial=judge.i;start_steps=judge.steps
        assert w.m.opt.timestep==.002 and len(PHASES)==12
        rng=np.random.default_rng([1901,i,j.get('seed',0)])
        seq=Phase();prefix=[]
        if s and 'mm09' in s:
            seq.__dict__.update(s['mm09']['seq']);prefix=s['mm09']['prefix']
            rng.bit_generator.state=s['mm09']['rng']
        if mode=='old':
            model,pkg=load(str(OLD/f"advance/models/{j['family']}/{j['seed']}/u131072.pt"),j['actor_sha'])
            buf=history(w,s)
        if mode in ('hybrid','visible'):
            pilot,h=frozen({},s,w);assert h==j['actor_sha']
        if j.get('model'):
            student=Policy(j);student.warm(np.asarray(prefix,'f'),j.get('warm',0))
        if camera:
            from scripts.mm09.vision import Observer
            nav=Observer(w,j)
        if mode=='dart':
            cal=np.load(locked(j['cal'],'calibration.npz'));scale=j['noise']
        if mode=='warp-transfer':
            from scripts.mm09.specialist import Transfer
            specialist=Transfer(j,w)
        if j.get('delta'):
            from scripts.mm09.residual import load_delta
            delta=load_delta(j['delta'])
        loads=[];curve=[];xyz=[];xs=[];ys=[];phases=[];valid=[];noise=[]
        errs=[];near=[];roundtrip=[];pieces=[];witness=[];transitions=[]
        switches=[];last_stage=None;peaks=np.zeros(12);excess=np.zeros(12,'i')
        actual=judge.observe
        def meter(*args,**kw):
            phase=judge.i;c=actual(*args,**kw);a=judge.last
            force=a['net_door_n'];peaks[phase]=max(peaks[phase],force);excess[phase]+=force>6.
            loads.append([phase,a['tcp_handle_m'],a['jaw_m'],force,*c.finger_normal,a['station_error_m'],a['heading_error_deg']])
            return c
        judge.observe=meter
        mp=w.writer.mapping;off=mp.offset[16:22];sc=mp.scale[16:22]
        hold=False;control=j.get('intervention','raw')
        limit=j.get('end',12);required=j.get('stages',[])
        t0=time.monotonic();seen=set();snapmarks=set();pulses=0;targeted=0
        stop_reason=None;frames=[];rows=[];cursor=0;clip_count=0
        while not o['done'] and judge.i<limit:
            step=w.tick-origin;ph=judge.i
            if cost['paid']>=j['bound']:raise RuntimeError('physics reservation exceeded')
            if ph in required and ph not in seen:
                with atomic(d/f's{ph:02}.zst') as f:f.write(capture(w,seq,xs,rng,j.get('actor_sha')))
                seen.add(ph)
            if j.get('verify') and w.teacher.phase=='pregrasp':
                dwell=getattr(w.teacher,'stable_geometry',0.)
                for t in (0.,.08,.14):
                    if t not in snapmarks and t-.010001<=dwell<=t+.010001:
                        pieces.append([capture(w,seq,xs,rng),[],t]);snapmarks.add(t)
            clean=o['expert'].copy();cmd=clean.copy()
            g,rot=geom(w.teacher.arm,w.teacher.scratch)
            x=feature(w,o)
            if camera:
                est,visible=nav.measure(o)
                if o['image'] is not None:
                    a=o['oracle'];diff=np.arctan2(est[2],est[3])-np.arctan2(a[2],a[3])
                    e=[1000*np.linalg.norm(est[:2]-a[:2]),abs(np.rad2deg(np.arctan2(np.sin(diff),np.cos(diff)))),1000*np.linalg.norm(est[4:7]-a[6:9])]
                    if np.linalg.norm(a[:2])<=.05:errs.append(e)
                    frames.append([w.tick,*est[:7],*a[:4],*a[6:9],*e])
                if mode in ('visual','distill'):x=nav.input(o,seq)
                else:x=privileged(x,seq,draw['goal'])
            else:x=privileged(x,seq,draw['goal'])
            if last_stage!=seq.stage:switches.append([step,seq.stage]);last_stage=seq.stage
            assisted=False
            if mode=='old':
                cmd=old_action(w,o,model,pkg,buf,x)
            elif mode in ('student','dagger','visual','distill','explore'):
                cmd=student.act(x,mp) if mode!="distill" else clean.copy()
                if j.get('record') or j.get('delta'):
                    base=cmd.copy();active=mode=='visual' or 1<=seq.stage<=3
                    state=np.r_[student.norm(x)[:111],base].astype('f')
                    if active and j.get('delta'):cmd+=delta(state)
                    elif active and (mode=='explore' or j.get('explore')):cmd+=rng.normal(size=9)*np.array([.001,.001]+[.002]*6+[.01])
                if mode=='distill':
                    oracle=privileged(feature(w,o),nav.reference,draw['goal'])
                    cmd=student.act(oracle,mp);clean=cmd.copy()
            elif mode=='codec':
                cmd,sat=codec(w,o,clean,j['head'],g,rot)
                roundtrip.append(np.r_[sat,abs(clean-cmd)])
            elif mode in ('hybrid','visible'):
                if mode=='visible':hold=hold or seq.stage>=1
                else:hold=ph>=2
                if not hold:cmd=pilot(o)
            elif mode in ('engine','vision','capture'):
                cmd=nav.action(o,est,visible)
            elif mode=='contact' and 3<=ph<=5:
                cmd[2:]=w.prev[16:]+j['gain']*(clean[2:]-w.prev[16:])
            elif mode=='warp-transfer':
                cmd=specialist.act(o,clean,w)
            elif mode=='dart':
                if ph==initial and 2<=step<7:
                    cell=cal['counts'][i%4,ph]
                    if cell<2:raise ValueError('empty DART covariance cell')
                    err=rng.multivariate_normal(np.zeros(9),cal['cov'][i%4,ph],check_valid='raise')
                    raw=cmd[2:8]+scale*err[2:8]
                    cmd[2:8]=np.clip(raw,-1,1);clip_count+=int((abs(raw)>1).any())
                    noise.append(cmd-clean);pulses+=int(np.max(abs(cmd-clean))>1e-7)
            if mode in ('old','student','dagger'):
                if control in ('vx','hold'):cmd[0]=0.
                if control in ('wz','hold'):cmd[1]=0.
                if control=='arm':cmd[2:]=clean[2:];assisted=True
                if control=='base':cmd[:2]=clean[:2];assisted=True
                branch=j.get('fork',0)
                if step>=branch and control in ('handoff','teacher','servo'):
                    if control=='teacher' or control=='handoff' and step<branch+50:
                        cmd=clean.copy();assisted=True
                    if control=='servo':
                        cmd[2:8]=w.prev[16:22]+np.clip(clean[2:8]-w.prev[16:22],-.008,.008);assisted=True
                if assisted:targeted+=1
            cmd=np.clip(cmd,-SCALE,SCALE)
            if j.get('model') and student.head=='B' and not assisted and mode!='distill':
                q=(o['p'][16:22]-off)/sc
                cap=np.minimum(.05,.028/sc)
                cmd[2:8]=np.clip(q+np.clip(cmd[2:8]-q,-cap,cap),-1,1)
            if j.get('collect') or ph in required or (required and ph<max(required)):
                xs.append(x);ys.append(clean);phases.append(ph);valid.append(bool(o['high9_valid']))
            if mode=='capture' and o['image'] is not None:rows.append(np.r_[x[:83],o['oracle'][:4],o['oracle'][6:9]])
            data=w.teacher.scratch;a=w.teacher.arm;b=w.m.body('m1_base_link').id
            rel=(data.site_xpos[a.grasp_id]-data.xpos[b])@data.xmat[b].reshape(3,3)
            margin=np.min(np.minimum(o['p'][16:22]-judge.ranges[:,0],judge.ranges[:,1]-o['p'][16:22]))
            tr=np.r_[w.tick,ph,w.teacher.index,g,clean,cmd,o['p'][22],judge.last.get('net_door_n',0.),rel,
                      o['p'][16:22],o['p'][35:39],margin,seq.stage,seq.dwell,mp.offset[16:22]+mp.scale[16:22]*cmd[2:8]]
            curve.append(tr)
            o=record_step(w,o,cmd,'teacher' if mode in ('clean','entry','measure','capture') or assisted else 'student',cost)
            near.append(judge.last['tcp_handle_m'])
            if j.get('record'):
                transitions.append(np.r_[state,cmd-base,2*(judge.i-ph)+5*judge.passed-2*bool(judge.failure),
                    -.05*max(0,judge.last['net_door_n']-5),-.1*(np.square(cmd-curve[-2][18:27]).sum() if step else 0),
                    -.3*np.square(cmd-base).sum(),float(o['done']),float(active)])
            for piece in pieces:
                if len(piece[1])<12:piece[1].append((clean,w.d.qpos.copy(),judge.i,judge.last['net_door_n']))
            if step%128==0:emit(d/'progress.json',paid=cost['paid'],steps=cost['steps'],phase=judge.i)
        for packed,reference,target in pieces:
            witness.append(verify_at(packed,reference,cost)|dict(target=target))
        if j.get('verify') and len(witness)!=3:raise ValueError('missing geometry dwell '+repr(snapmarks))
        arr=w.writer.arrays;trace=np.asarray(curve,'f');wave=np.asarray(loads,'f')
        assert len(wave)==judge.steps-start_steps and len(trace)==w.tick-origin
        with atomic(d/'motion.npz') as f:
            np.savez_compressed(f,qpos=np.asarray(arr['qpos'])[origin:],qvel=np.asarray(arr['qvel'])[origin:],
                t=np.asarray(arr['t'])[origin:],commands=np.asarray(arr['high9_applied'])[origin:],trace=trace,force=wave)
        if j.get('warp_input'):
            parts={};phase_series=np.asarray(arr['judge_phase'])
            for stage in (2,3,4,5,6,7):
                qix=np.flatnonzero(phase_series==stage)
                if len(qix)==0:continue
                start_index=int(qix[0])
                if stage==2:start_index=max(start_index,int(qix[-1])-24)
                if len(arr['applied_ctrl'])-start_index<25:continue
                parts[f'{stage}_q']=arr['qpos'][start_index]
                parts[f'{stage}_v']=arr['qvel'][start_index]
                parts[f'{stage}_ctrl']=np.asarray(arr['applied_ctrl'][start_index:start_index+25])
            with atomic(d/'warp.npz') as f:np.savez_compressed(f,**parts)
        if transitions:
            with atomic(d/'transitions.npy') as f:np.save(f,np.asarray(transitions,'f'))
        if camera:
            with atomic(d/'sensors.npz') as f:
                values=dict(errors=np.asarray(errs),frames=np.asarray(frames),predictions=np.asarray(nav.log))
                if mode=='capture':
                    values.update({k:np.asarray(arr[k])[:len(rows)] for k in ('rgb','depth','depth_valid')})
                    values['labels']=np.asarray(rows,'f')
                np.savez_compressed(f,**values)
        if j.get('collect'):
            ax=np.asarray(xs,'f');y=np.asarray(ys,'f');good=np.asarray(valid,bool)
            B=y.copy();B[:,2:8],sat=encode_local((ax[:,16:22]-off)/sc,y[:,2:8],sc)
            if mode=='warp-transfer':y=trace[:,18:27].copy();B=y.copy();B[:,2:8],sat=encode_local((ax[:,16:22]-off)/sc,y[:,2:8],sc)
            if mode=='dart' and (not judge.passed or (scale>0 and not pulses)):good[:]=False
            if mode=='dagger':
                bad=np.where(~good)[0]
                if len(bad):good[bad[0]:]=False
                if judge.failure:good[-5:]=False
            with atomic(d/'data.npz') as f:
                np.savez_compressed(f,x=ax,A=y,B=B,valid=good,phase=np.asarray(phases),offset=off,scale=sc,
                                    applied=trace[:,18:27],residual=trace[:,18:27]-y)
        idx=int(np.argmin(near));n=len(near)
        retreat=next((k for k in range(idx+1,n) if near[k]>near[idx]+.005),n-1)
        deviate=next((k for k,t in enumerate(trace) if max(abs(t[11:17]-t[20:26]))>.01),0)
        failure=(judge.failure or {}).get('reason')
        return dict(task=draw['side']+str(draw['goal']),draw=draw['id'],split=draw['split'],i=i,
          mode=mode,intervention=control,origin_tick=origin,inherited=initial,events=judge.i,added=judge.i-initial,
          terminal=bool(o['done']),new_grip=bool(initial<4<=judge.i),full_from_start=bool(origin==0 and judge.passed),
          success=bool(judge.passed),physical_commands=0,official_score=False,assisted=bool(targeted or mode in ('hybrid','visible','clean','measure','entry','codec','contact','warp-transfer','distill')),
          takeovers=targeted,actor_sha=j.get('actor_sha'),panel=j.get('panel'),family=j.get('family'),rung=j.get('rung'),seed=j.get('seed'),
          residual_sha=j.get('delta'),failure=failure,first_failure=judge.failure,event_log=judge.events[initial:],
          decisions=n,substeps=judge.steps-start_steps,elapsed=time.monotonic()-t0,peaks_N=peaks.tolist(),over6_ms=(2*excess).tolist(),
          force_peak=float(wave[:,3].max()),nearest_tcp_m=float(wave[:,1].min()),nearest20_m=float(min(near)),
          dwell5_ms=int(2*(wave[:,1]<=.005).sum()),fork_ticks=[deviate,idx,max(idx,retreat-1)],
          station={str(k):bool(len(wave)>=500*k and wave[500*k-1,6]<=.02 and wave[500*k-1,7]<=2) for k in (1,3,5,8)},
          valid=int(good.sum()) if j.get('collect') else None,pulses=pulses,noise_peak=float(np.max(abs(np.asarray(noise)))) if noise else 0.,
          noise_clipped=clip_count,checks=witness,switches=switches,codec=np.mean(roundtrip,0).tolist() if roundtrip else None,
          near_frames=len(errs),p95=np.quantile(errs,.95,axis=0).tolist() if errs else None,
          vision=nav.summary() if nav else None,ik_failures=getattr(w,'ik_failures',0))
    finally:
        if nav:nav.close()
        w.close()
