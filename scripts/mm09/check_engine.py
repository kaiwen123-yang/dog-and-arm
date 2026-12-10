"""Re-execute only the decision layer against fixed real simulated sensor histories."""
from scripts.mm09.common import *
import numpy as np
from scripts.mm09.vision import Observer,velocity
from scripts.mm09.student import SCALE
from scripts.multimodal.obs_native import World

def audit(k):
    res=result(k);job=read(locked(k,'job.json'))
    assert job['mode']=='engine' and job.get('replace','none')=='none' and job['fusion']=='filter'
    assert not res['assisted'] and not res['inherited'] and res['vision']['refused']==0
    with np.load(locked(k,'motion.npz')) as m:
        q=m['qpos'];v=m['qvel'];t=m['t'];cmd=m['commands'];trace=m['trace'];force=m['force']
    with np.load(locked(k,'sensors.npz')) as m:
        stream={int(x[0]):x[1:8].astype('f') for x in m['frames']};log=m['predictions']
    n=len(cmd);assert n==len(log)==res['decisions']
    rng=np.random.default_rng(191231);out=[]
    for private in (False,True):
        w=World(R,draws('engineering')[res['i']]);agent=Observer(w,job)
        try:
            commands=[];cursors=[];est=None
            for ix in range(n):
                p=w.writer.sensors.proprio(q[ix],v[ix])
                if ix in stream:est=stream[ix].copy()
                else:
                    angle=.02*float(p[-3:]@-p[-6:-3]);a=angle
                    est[0]-=.02*velocity(p,agent.nav.coefs)
                    est[:2]=np.array([[np.cos(a),np.sin(a)],[-np.sin(a),np.cos(a)]])@est[:2]
                    yaw=np.arctan2(est[2],est[3])-a
                    est[2:4]=[np.sin(yaw),np.cos(yaw)]
                o=dict(p=p,prev=np.r_[np.zeros(16),cmd[ix-1,2:]] if ix else np.zeros(23),executor=np.zeros(4),
                    time=t[ix],image=None,image_t=t[ix-ix%5],phase=int(trace[ix,1]),teacher_phase=int(trace[ix,2]),
                    expert=trace[ix,9:18],oracle=np.zeros(25),object=np.zeros(5),steps=ix*10)
                if private:
                    o.update(oracle=rng.standard_normal(25),object=rng.standard_normal(5),expert=rng.standard_normal(9),
                             phase=int(rng.integers(12)),teacher_phase=int(rng.integers(13)),steps=int(rng.integers(100000)))
                agent.ticks+=1
                commands.append(np.clip(agent.action(o,est,True),-SCALE,SCALE));cursors.append((agent.cursor,int(agent.armed)))
            out.append((np.stack(commands),np.array(cursors)))
        finally:agent.close();w.close()
    mismatch=int(np.sum(np.any(out[0][1]!=log[:,3:5],axis=1)))
    err=float(np.max(abs(out[0][0]-cmd)))
    assert np.array_equal(out[0][0],out[1][0]) and np.array_equal(out[0][1],out[1][1])
    assert mismatch==0 and err<2e-6,(k,mismatch,err)
    return dict(name=k,at=now(),n=n,exposures=len(stream),source=res['files']['motion.npz'],estimates=res['files']['sensors.npz'],
                full=res['full_from_start'],events=res['events'],step_count=res['substeps'],actor=res['actor_sha'],
                commands_changed=0,mode_changed=0,max_abs_replay_error=err,template_mismatch=mismatch,
                signal='logged 10 Hz filtered estimates + encoder/gyro integration between exposures; 50 Hz controller',
                scope='fixed observation test of high-level commands and routing; no new native score or camera inference',
                modified=['oracle','object','expert','phase','teacher_phase','steps'],peak_N=float(force[:,3].max()))
if __name__=='__main__':
    items=[audit(f'estimated-{i:04}') for i in range(8)]
    print([(x['name'],x['n'],x['max_abs_replay_error']) for x in items])
    write(R/'decisions/engineering-fixed-stream.json',dict(at=now(),cases=items,tested=sum(x['n'] for x in items),changed=0,physical_commands=0))
