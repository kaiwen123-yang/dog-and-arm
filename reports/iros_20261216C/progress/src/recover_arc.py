"""After an actual retreat, test a gradual handoff to the original arc servo. No reset or extra regrasp budget."""
from lanes import *
from buffer import Buffered,mk
from reseat import ramp,slew
from allocation import Allocation
class Restart(Buffered):
    def __init__(self,c):
        super().__init__(c)
        self.relief_state=0.;self.detected_at=None;self.handoff=0.
        self.slack=0.;self.clasp=0.;self.yield_extra=0.;self.ext=0.
    def goal(self,phase,xy,yaw,theta,goal):
        xy=super().goal(phase,xy,yaw,theta,goal)
        if phase!='open' or self.old_z is None:return xy
        lost=self.peaktravel-self.angle
        recovery,back,step,pinch=self.c['reopen_options']
        if self.detected_at is None and self.trigger is not None:
            # A change in sign of the estimated resistance following actual rollback,
            # or a repeated near-stationary interval under light residual, precedes re-entry.
            if (lost>1.5 and self.fast<-.19 and self.arc_vel<-.23) or (self.lag_time>.74 and self.fast<1.78):
                self.detected_at=[self.tm,self.angle,self.fast,self.arc_vel,self.contact_z]
        if self.detected_at is None:return xy
        dt=self.tm-self.detected_at[0]
        pulse=ramp(dt/.35)*(1.-ramp((dt-.56)/.45))
        self.handoff=ramp((dt-.45)/recovery)
        self.yield_extra=back*pulse
        self.slack=pulse*pinch
        target=step*ramp((dt-1.)/1.)*ramp((1.67-self.arc_vel)/1.32)*(1.-ramp((self.err-3.48)/1.19))*(1.-ramp((self.angle-48.)/9.))
        self.ext=slew(self.ext,target,2.)
        return xy
    def step(self,m,d):
        nominal=self.jaw
        try:
            self.jaw=nominal*(1.-self.handoff)-self.slack
            assert -3.601<=self.jaw<=2.851
            super().step(m,d)
        finally:
            self.jaw=nominal
    def tweak(self,phase,p,R,a):
        first,W=super().tweak(phase,p,R,a)
        if self.detected_at is None or phase not in ('open','hold'):return first,W
        base,V=Allocation.tweak(self,phase,p,R,a)
        assert np.allclose(W,V,atol=1e-12,rtol=0.)
        return first+self.handoff*(base-first)+.001*(self.yield_extra*W[:,2]+self.ext*np.r_[self._robot_t,0.]),W
    def finalize(self,r,flag):
        r=super().finalize(r,flag);r['detected_unload']=self.detected_at;return r
styles=[[1.4,0.,0.,0.],[1.3,2.0,.85,1.8],[2.1,3.45,1.1,3.6],[.9,2.65,1.65,2.],[2.25,0.,1.5,0.]]
def sample(i,p,j):
    return dict(mk(getold('pull60',i,p)['case'],1),group='reopen'+str(j),reopen_options=styles[j])
def panels():
    return {nm:[sample(i,p,j)for i,p in tasks for j in range(len(styles))]for nm,tasks in [
        ('reopenA',[(908,'sustain'),(906,'sustain'),(908,'release')]),
        ('reopenB',[(i,'sustain')for i in [901,902,903,904,905,907]]),
        ('reopenC',[(i,p)for i in (906,908) for p in ('quiet','reverse')]+[(906,'release')])]}
def check(r):
    b=P('receipts')/(r['id'].replace(r['group'],'buffer1')+'.json')
    if b.exists():
        a=read(b)
        assert r['prefix']==a['prefix']and r['initial']==a['initial']and r['opening']==a['opening']
        if r['detected_unload'] is None:assert r['digest']==a['digest']
    assert sha((ROOT/'decisions'/(r['id']+'.npz')).read_bytes())==r['decision_sha']
if __name__=='__main__':lane('reopen',Restart,panels(),['align','recover','buffer','recover_arc'],4,check)
