"""Pre-register a separate fixed 8-draw simulation panel before any of its openings.
The development algorithms are frozen. Never run a suffix without a physical prefix.
"""
import random
import gate
import opening as o
import follow
import pushprefix
from opening import *
from concurrent.futures import ProcessPoolExecutor,as_completed
from unittest.mock import patch
from collections import deque

def design():
    reg={}
    for i in range(8):
        slot=721+i
        key='fresh60_'+str(slot)
        c=inputs()['pull60_40']['c']
        rng=random.Random(1600120000+slot)
        u=lambda a,b:round(rng.uniform(a,b),7)
        low,high=[(.08,.18),(.30,.56),(.65,.86),(1.01,1.25)][i//2]
        e=dict(c['env'],slot=slot,split='unseen_close16',dx=u(-.012,.012),dy=u(-.012,.012),
               yaw_deg=u(-1.6,1.6),mass_scale=u(.9,1.25),wheel_mu=u(.82,1.12),
               finger_mu=u(.90,1.12),friction_Nm=u(low,high),damping_Nms=u(.28,.54),
               blind_sensor_seed=1632000+slot,delay=i%4,sigma_N=u(.03,.11),bias_N=u(-.12,.12))
        reg[key]=dict(c=dict(c,group='new16',env=e,dr='both'),goal=60,source=None)
    return reg
def freeze():
    v=dict(inputs=design(),code={k:sha((ROOT/'src'/k).read_bytes()) for k in
        ('fresh.py','opening.py','closing.py','tail.py','distal.py','probe.py','gate.py')},
        suffix=['gate_return','gate_station','free'],trigger='OPEN samples [6,20) mean world Fx >= 0.95 N',
        failed_open='Count in end-to-end denominator. Do not fabricate a loaded state.')
    target=ROOT/'fresh.plan.json'
    if target.exists():assert read(target)==v
    else:put(target,v)
    return v
def prefix(name):
    measurements=[]
    history=deque(maxlen=10)
    capture=follow.Tracking.observe
    def record(self,m,d,t,q,v,target,phase,contacts):
        if phase=='open' and (self.k-1)%10==0 and len(measurements)<20:
            x=self.ctrl.log[-1]
            assert len(history)==10 and x[0]==self.k-1
            fd,fh=np.mean(history,axis=0)
            assert np.allclose(fh,x[-3:],atol=1e-10)
            measurements.append([int(x[0]),*contacts.door_force,*contacts.hand_force,*fd,*fh,*x[37:43]])
        history.append(np.r_[contacts.door_force,contacts.hand_force].reshape(2,3))
        return capture(self,m,d,t,q,v,target,phase,contacts)
    with patch.object(o,'inputs',design),patch.object(follow.Tracking,'observe',record):
        row=o.execute(name)
    out=P('signals')/(name+'.json')
    if not out.exists():
        put(out,dict(name=name,opening=row.get('opening'),samples=measurements,rows=len(measurements)))
    print(now(),name,'prefix',row['ready'],row.get('failure'),row['angle_deg'],flush=True)
    return row
def run():
    with P('fresh.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        P('signals').mkdir(exist_ok=True)
        plan=freeze()
        names=list(plan['inputs'])
        # Submit a single worker until the first 3-worker regression finishes.
        while names and not P('gate.done.json').exists():
            with ProcessPoolExecutor(max_workers=1,max_tasks_per_child=1) as pool:
                pool.submit(prefix,names.pop(0)).result()
        if names:
            with ProcessPoolExecutor(max_workers=3,max_tasks_per_child=1) as pool:
                for key in list(pool.map(prefix,names)):pass
        cases=[k for k in plan['inputs'] if read(OUT/(k+'_open.json'))['ready']]
        with P('close.lock').open('a') as writer:
            fcntl.flock(writer,fcntl.LOCK_EX)
            freeze()
            stamp=sha(P('src/closing.py').read_bytes())
            tasks=[(k,'free',dict(speed=1.8,lead=.4),stamp) for k in cases]
            with ProcessPoolExecutor(max_workers=3) as pool:list(pool.map(gate.c.run,tasks))
            gate.run('fresh_pair',cases,workers=3)
            put(P('fresh.done.json'),dict(prefix=8,held=len(cases),suffix=3*len(cases),at=now()))
if __name__=='__main__':run()
