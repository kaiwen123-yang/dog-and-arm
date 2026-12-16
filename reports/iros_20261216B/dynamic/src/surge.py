"""Two adverse roots, three release conditions, three causal responses.
All results stay separate from the frozen six-policy experiment."""
from compliant import Compliant
from program import FULL,alter,parent
from factor import integrity,boot,read,sha,save,key,ROOT,now
from pathlib import Path as P
import engine,guard92,follow,allocation,os,fcntl,math,json,numpy as np
from preflight import verified
from reseat import ramp,slew
from unittest.mock import patch
from concurrent.futures import ProcessPoolExecutor
OUT=ROOT/'extra/surge'
class Surge(Compliant):
    def __init__(self,c):
        super().__init__(c)
        self.kind=c['surge'];self.speed=0.;self.slow=0.;self.recent=0.
        self.u_yield=self.u_ret=self.uv=self.uz=self.enabled=0.
        self.peak=np.zeros(3)
        self.begin=None
    def observe(self,m,d,t,q,v,target,phase,c):
        super().observe(m,d,t,q,v,target,phase,c)
        if phase!='open' or self.kind=='reference':return
        # Capture the change in velocity, in degrees per second. The observer has no event times.
        self.speed+=.24*(self._speed_now-self.speed)
        self.slow+=.008*(self.speed-self.slow)
        self.recent=max(self.load_gate,.997*self.recent)
        evidence=ramp((self.speed-self.slow-.28)/.82)*ramp((self.recent-.14)/.4)
        self.enabled=max(evidence,.9982*self.enabled)
        if self.enabled>.25 and self.begin is None:self.begin=(self.k-1-self.start)*.002
        # Follow an accelerating handle without injecting a large position jump.
        velocity=max(0.,self.speed-self.slow)*12.74
        self.uv=.994*self.uv+.002*self.enabled*min(40.,velocity)
        self.uv=min(self.uv,2.85)
        self.uz=0.
        if self._pull and self.kind=='relax':
            # Deeper-than-target grip after reversal. Back the fingers out smoothly.
            self.uz=2.40*ramp((-self.z_forecast-.94)/2.05)*ramp((self.angle-13.)/6.)*(1.-ramp((self.angle-37.)/8.))
    def goal(self,phase,xy,yaw,theta,goal):
        dst=super().goal(phase,xy,yaw,theta,goal)
        if self.kind!='reference':
            tgt=self.uv if phase=='open' else 0.
            self.u_yield=slew(self.u_yield,tgt,26.)
            self.u_ret=slew(self.u_ret,self.uz if phase=='open' else 0.,2.9)
            self.peak=np.maximum(self.peak,[self.enabled,self.u_yield,self.u_ret])
        return dst
    def tweak(self,phase,p,R,a):
        p,R=super().tweak(phase,p,R,a)
        if phase in ('open','hold') and self.kind!='reference':
            tx,ty=self._robot_t
            p=p+.001*(self.u_yield*np.array([tx,ty,0.])-self.u_ret*R[:,2])
        return p,R
    def finalize(self,r,flag):
        with patch.object(engine,'ROOT',OUT),patch.object(follow,'ROOT',OUT),patch.object(guard92,'ROOT',OUT),patch.object(allocation,'ROOT',OUT):
            r=super().finalize(r,flag)
        r.update(surge=dict(first=self.begin,peak=self.peak.tolist()))
        return r
def execute(c):
    integrity()
    p=OUT/'receipts'/(key(c)+'.json')
    if not p.exists():
        r=engine.run(c)
        r.update(case=c,build=stamp,completed=now())
        assert r['id']==key(c) and r['prefix']==parent(c['task'],c['env']['slot'],c['profile'])['prefix']
        verified(OUT,r)
        assert sha((OUT/'decisions'/(r['id']+'.npz')).read_bytes())==r['decision_sha']
        if c['env']['slot']==620 and c['surge']=='reference':
            previous=read('receipts/secondbound-pull60-620-both-'+c['profile']+'-p6.json')
            for col in ['digest','physical_sha','trace_sha','contact_trace_sha']:assert r[col]==previous[col]
        save(p,r)
    r=read(p)
    assert r['case']==c and r['build']==stamp
    verified(OUT,r)
    print(now(),r['id'],r['pass_strict'],r['failure'],r['surge'],flush=True)
    return (r['id'],r['pass_strict'],r['off_fingers'],r['door_deg'],r['peak_N'],r['tcp_mm'],r['failure'],r['surge'],r['steps'])
if __name__=='__main__':
    with P('surge.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        boot(Surge)
        for name in ['receipts','decisions','snapshots','films','contacts']:(OUT/name).mkdir(parents=True,exist_ok=True)
        files=FULL+['src/compliant.py','src/surge.py']
        hashes={p:sha(P(p).read_bytes()) for p in files}
        stamp=sha(json.dumps(hashes,sort_keys=True).encode())
        jobs=[]
        for p in ['reverse','release','quiet']:
            for i,t in [(615,'push25'),(620,'pull60')]:
                for y in ['reference','yield','relax']:
                    if y=='relax' and i==615:continue
                    c=parent(t,i,p)['case']
                    jobs.append(alter(c,'surge'+y,'whole','depth',generation='guarded',surge=y))
        assert len(jobs)==15
        reg=dict(build=stamp,sources=hashes,jobs=jobs)
        meta=OUT/'registry.json'
        if meta.exists():assert read(meta)==reg
        else:save(meta,reg)
        with ProcessPoolExecutor(max_workers=2) as pool:
            allrows=[]
            for i in range(0,len(jobs),2):
                import time,shutil
                while P('HOLD').exists() or shutil.disk_usage(ROOT).free<60*2**30 or float(P('/sys/fs/cgroup/memory.pressure').read_text().split()[1].split('=')[1])>.5:time.sleep(10)
                allrows.extend(pool.map(execute,jobs[i:i+2]))
        save(OUT/'done.json',dict(at=now(),n=len(allrows),steps=sum(t[-1]for t in allrows),cases=allrows))
