"""Follow-up engineering probe on a previously identified force reversal. No policy sees the event schedule."""
import surge as s
from surge import ROOT,P,np,patch,save,key,parent,alter,read,sha,fcntl,ramp,slew,ProcessPoolExecutor
from compliant import Compliant
import math
class YieldXY(s.Surge):
    def __init__(self,c):
        super().__init__(c)
        self.adm_xy=np.zeros(2)
        self.force0=np.zeros(2)
        self.ref_xy=np.zeros(2)
        self.peak_mm=np.zeros(2)
        self.last_fast=-1
    def observe(self,m,d,t,q,v,target,phase,c):
        super().observe(m,d,t,q,v,target,phase,c)
        if phase!='open' or not self.ctrl.log:return
        x=self.ctrl.log[-1]
        if self.last_fast==int(x[0]):return
        self.last_fast=int(x[0])
        ft=np.asarray(x[40:42])
        if self.enabled<.05:self.force0+=.22*(ft-self.force0)
        # Estimate a compliant displacement in the measured rotating tangent and radial frame,
        # fading when contact returns to the original range. No future reference or torque timing.
        unit=np.asarray(self._robot_t);rad=np.array([unit[1],-unit[0]])
        kt,kr,kv,lag=self.c['response']
        adm=kt*max(0.,float((ft-self.force0)@unit))*unit+kr*float(ft@rad)*rad
        aim=(kv*self.uv*unit+adm*self.enabled)
        length=np.linalg.norm(aim)
        self.ref_xy=aim/max(1.,length/3.7)
    def goal(self,phase,xy,yaw,theta,goal):
        ret=super().goal(phase,xy,yaw,theta,goal)
        aim=self.ref_xy if phase=='open' else np.zeros(2)
        gain=.002/self.c['response'][3]
        u=gain*(aim-self.adm_xy)
        self.adm_xy+=u/max(1.,np.linalg.norm(u)/.08)
        self.peak_mm=np.maximum(self.peak_mm,abs(self.adm_xy))
        return ret
    def tweak(self,phase,p,R,a):
        # Replace the earlier one-dimensional surge term.
        p,R=Compliant.tweak(self,phase,p,R,a)
        if phase in ('open','hold') and self.adm_xy.any():p=p+.001*np.r_[self.adm_xy,0.]
        return p,R
    def finalize(self,r,flag):
        r=super().finalize(r,flag)
        r.update(max_follow_xy_mm=self.peak_mm.tolist())
        return r
def panel():
    # Gain units are mm/N, mm/N, unitless and seconds. Candidate zero has the same command as reference.
    knobs=[(0,0,0,.05),(.25,0.,.65,.04),(.18,.45,.45,.028),(.0,.7,0.,.025),
       (.0,.62,.85,.025),(.4,.6,.3,.045),(.0,-.4,.9,.035),(.36,.24,.65,.035)]
    def case(i,k,p):
        return alter(parent('push25',k,p)['case'],'xy%02d'%i,'whole','depth',generation='guarded',surge='xy',response=list(knobs[i]))
    return [case(i,615,'reverse')for i in range(len(knobs))],case
def run():
    s.OUT=ROOT/'extra/admittance_v2'
    s.Surge=YieldXY
    jobs,make=panel()
    s.boot(YieldXY)
    for name in ['receipts','decisions','snapshots','films','contacts']:(s.OUT/name).mkdir(parents=True,exist_ok=True)
    files=s.FULL+['src/compliant.py','src/surge.py','src/admittance.py']
    hashes={p:sha(P(p).read_bytes())for p in files}
    s.stamp=sha(s.json.dumps(hashes,sort_keys=True).encode())
    spec=dict(build=s.stamp,sources=hashes,jobs=jobs)
    p=s.OUT/'registry.json'
    if p.exists():assert read(p)==spec
    else:save(p,spec)
    def collect(jobs):
        data=[]
        for i in range(0,len(jobs),2):
            while (ROOT/'HOLD').exists() or float(P('/sys/fs/cgroup/memory.pressure').read_text().split()[1].split('=')[1])>.5:time.sleep(10)
            data.extend(pool.map(s.execute,jobs[i:i+2]))
        return data
    with ProcessPoolExecutor(max_workers=2)as pool:
        rows=collect(jobs)
        a=read(s.OUT/'receipts'/(key(jobs[0])+'.json'));b=read('extra/surge/receipts/surgereference-push25-615-both-reverse-p6.json')
        assert all(a[x]==b[x]for x in ('physical_sha','trace_sha','digest','contact_trace_sha'))
        win=min(range(1,len(rows)),key=lambda i:(not rows[i][1],rows[i][2],rows[i][4],rows[i][-1]))
        extra=[]
        if rows[win][1]:
            transfer=[make(win,k,t)for k in (612,615,616)for t in ['quiet','sustain','release','reverse'] if (k,t)!=(615,'reverse')]
            target=s.OUT/'transfer.json'
            if target.exists():assert read(target)==transfer
            else:save(target,transfer)
            extra=collect(transfer)
        save(s.OUT/'done.json',dict(n=len(rows)+len(extra),winner=win if rows[win][1] else None,
            steps=sum(x[-1]for x in rows+extra),rows=rows,extra=extra))
if __name__=='__main__':
    import time
    with P('xy.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run()
