"""Development only. Rotate at approach to change direction of available normal reaction.
No online read of perturbation, ID, torque, time of application, or future data.
"""
from lanes import *
from reseat import ramp,slew
from scipy.spatial.transform import Rotation
import lanes
class Oriented(Allocation):
    def __init__(self,c):
        super().__init__(c)
        self.beta,self.seat,self.lead,self.side,self.jaw=c['align']
        self.lean=self.seat;self.advance=self.grip_add=self.corner=self.angle_bias=0.
        self.wrist_log=[];self.observed=0.;self.net_arc=0.;self.last_ang=0.;self.comp=0.
        self.readiness=0.;self.transverse=0.;self.start_valid=False
    def observe(self,m,d,t,q,v,target,phase,c):
        super().observe(m,d,t,q,v,target,phase,c)
        if phase!='open':return
        k=self.k-1-self.start
        self.net_arc+=.008*(self._speed_now-self.net_arc)
        if (self.k-1)%10==0:
            x=self.ctrl.log[-1][40:43]
            self.observed+=.42*(np.linalg.norm(x)-self.observed)
            self.transverse+=.42*(float(x[:2]@[self._robot_t[1],-self._robot_t[0]])-self.transverse)
        if k%50==0:self.wrist_log.append([k,self.angle,self.net_arc,self.err,self.contact_z,self.observed,self.advance,self.corner,self.lean,self.grip_add,self.transverse])
    def goal(self,phase,xy,yaw,theta,goal):
        dst=super().goal(phase,xy,yaw,theta,goal)
        if phase!='open' or self.old_z is None:return dst
        # Measured load and axial travel both have to be admissible to request faster progress.
        z=self.z_forecast
        risk=max(ramp((z-2.3)/1.70),ramp((self.err-3.45)/1.23))
        fraction=ramp((self.tm-.18)/1.25)
        urgency=ramp((2.25-self.net_arc)/1.9)
        gate=1.-ramp((self.observed-3.75)/1.45)
        self.lean=slew(self.lean,self.seat*(1.-ramp((self.tm-.4)/2.3)),2.5)
        desired=fraction*(self.lead*urgency*gate*(1.-risk)-risk*3.3-.7*ramp((-z-1.55)/1.8))
        self.advance=slew(self.advance,desired*(1.-ramp((self.angle-47.)/10.)),6.)
        self.corner=slew(self.corner,self.side*fraction*(1.-ramp((self.angle-31.)/16.)),3.)
        self.grip_add=slew(self.grip_add,self.jaw*fraction*(1.-ramp((self.angle-36.)/14.)),3.6)
        return dst
    def step(self,m,d):
        # Always use 5-tick causal interpolation; an empty early gate should not bypass it.
        old=self.opt.get('interp')
        try:
            self.opt['interp']=5
            if self.phase=='open'and self.grip_add:d.ctrl[22]=np.clip(d.ctrl[22]-.0005*self.grip_add,.001,.025)
            super().step(m,d)
        finally:
            if old is None:self.opt.pop('interp',None)
            else:self.opt['interp']=old
    def tweak(self,phase,p,R,a):
        if phase not in ('pregrasp','approach_arm','grasp','open','hold'):return super().tweak(phase,p,R,a)
        # Keep a smooth relative heading as the handle turns. Unwind before terminal reach.
        gain=1.-ramp((a-13.)/38.)
        angle=gain*(self.beta+1.10*min(25.,a))
        W=Rotation.from_euler('z',angle,degrees=True).as_matrix()@R
        if phase in ('pregrasp','approach_arm','grasp'):
            return p+.001*self.seat*W[:,2],W
        t=np.r_[self._robot_t,0.]
        return p+.001*(self.advance*t+self.lean*W[:,2]+self.corner*W[:,1]),W
    def finalize(self,r,flag):
        r=super().finalize(r,flag)
        r['angular_feedback']=np.round(self.wrist_log,5).tolist()
        return r
angles=[[-30.,1.85,1.25,0.,2.],[-17.,1.85,1.25,0.,2.],[0.,1.85,1.25,0.,2.],
        [17.,1.85,1.25,0.,2.],[30.,1.85,1.25,0.,2.],[-17.,.15,.85,-1.85,1.5],
        [17.,.15,.85,1.85,1.5],[0.,0.,1.15,1.2,2.]]
def case(i,p,n):
    return dict(getold('pull60',i,p)['case'],group=f'align{n}',align=angles[n],hand='depth')
def check(r):
    a=getold('pull60',r['env'],r['profile'])
    assert r['initial']==a['initial']and r['case']['env']==a['case']['env']
    assert sha((ROOT/'decisions'/(r['id']+'.npz')).read_bytes())==r['decision_sha']
def separate(rows):
    groups={}
    for k in sorted({r['group']for r in rows}):
        v=[r for r in rows if r['group']==k]
        groups[k]=compare(v)['by_group'][k]
    return dict(received=len(rows),by_group=groups)
def main():
    integrity()
    files=FULL+['src/lanes.py','src/align.py']
    with P('align.lock').open('a')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        boot(Oriented)
        f.limit_raw=f.limit
        def allocate(prev,active):return cap(prev,active,4)
        def record(path,data):save('align.status.json' if str(path)=='status.json' else path,data)
        def factory(*args,**kwargs):return ProcessPoolExecutor(max_workers=4)
        writeplan(P('delivery/align.design.json'),dict(parameters=angles,focus=[906,908],screen='strict count, reached 55 s or completion, minimum terminal angle, summed angle, lower peak load, order',max_follow=3))
        with patch.object(f,'limit',allocate),patch.object(f,'save',record),patch.object(f,'ProcessPoolExecutor',factory):
            a=[case(i,'sustain',j)for i in [908,906] for j in range(len(angles))]
            preserved=[read(p) for p in sorted(P('receipts').glob('rotate*.json'))]
            assert len(preserved)==2 and all(not r['open_steps'] for r in preserved)
            writeplan(P('delivery/rotateA.aborted.json'),dict(reason='parent samples name conflict, no new controller action',preserved=[r['id'] for r in preserved],superseded='alignA'))
            skip={r['id'].replace('rotate','align') for r in preserved}
            v=list(wave('alignA',[c for c in a if key(c)not in skip],files,check).values())
            screen=v+[dict(r,group=r['group'].replace('rotate','align')) for r in preserved]
            def rank(j):
                rows=[q for q in screen if q['group']==f'align{j}']
                return (sum(q['pass_strict']and not q['off_fingers']for q in rows),
                    sum(q['open_steps']>=27500 or q['pass_strict'] for q in rows),
                    min(q['door_deg']for q in rows),sum(q['door_deg'] for q in rows),-max(q['peak_N']for q in rows),-j)
            chosen=[j for j in sorted(range(len(angles)),key=rank,reverse=True) if any(q['open_steps']>750 and q['group']==f'align{j}' for q in v)][:3]
            writeplan(P('delivery/align.selection.json'),dict(chosen=chosen,ranking=[rank(i)for i in range(len(angles))]))
            stages=['alignA']
            if chosen:
                b=[case(i,'sustain',j)for i in [901,902,903,904,905,907]for j in chosen]
                b+=[case(i,p,j)for i in [906,908]for p in ('quiet','release','reverse') for j in chosen]
                v+=list(wave('alignB',b,files,check).values())
                stages.append('alignB')
            save('delivery/align.done.json',dict(separate(v),phases=stages,at=now()))
if __name__=='__main__':main()
