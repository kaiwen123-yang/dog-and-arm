"""Bounded tangential feed, measured net progress and contact windows. All original clocks and release actions retained."""
from lanes import *
from reseat import ramp,slew
from collections import deque
class Arc(Allocation):
    def __init__(self,c):
        super().__init__(c)
        self.advance_mm=self.bias_mm=self.reserve_N=0.
        self.arc_command=c['arc']
        self.hist=deque(maxlen=26);self.pace=0.
        self.demand=0.;self.seen=None;self.delta=[]
        self.force_n=0.;self.resistance=0.;self.yield_mm=0.;self.bearing=0.
        self.lean=0.;self.v=0.;self.passive_load=0.
    def observe(self,m,d,t,q,v,target,phase,c):
        super().observe(m,d,t,q,v,target,phase,c)
        if phase!='open' or (self.k-1)%10:return
        self.hist.append(self.angle)
        self.pace=(self.angle-self.hist[0])/max(.02,.02*(len(self.hist)-1))
        f=self.ctrl.log[-1][40:43]
        self.force_n+=.38*(float(np.linalg.norm(f))-self.force_n)
        self.resistance+=.38*(-float(f[:2]@self._robot_t)-self.resistance)
        if (self.k-1)%50==0:
            self.delta.append([self.k-1-self.start,self.angle,self.pace,self.err,self.contact_z,self.force_n,self.advance_mm,self.bias_mm])
    def goal(self,phase,xy,yaw,theta,goal):
        base=super().goal(phase,xy,yaw,theta,goal)
        if phase!='open':self.advance_mm=slew(self.advance_mm,0.,5.);self.bias_mm=slew(self.bias_mm,0.,3.);return base
        start,stroke,nudge=self.arc_command
        remaining=goal-self.angle
        window=ramp((self.angle-start)/4.0)*ramp((remaining-.08)/.72)
        # Need is relative to a target speed and the actual remaining task budget.
        required=max(1.9,min(3.2,remaining/max(.5,54.-self.tm)))
        low=ramp((required+.12-self.pace)/1.2)
        support=(1.-ramp((self.err-3.70)/1.07))*(1.-ramp((self.force_n-3.18)/1.58))
        go=low*support*(1.-self.brake_gate)
        self.advance_mm=slew(self.advance_mm,window*stroke*go,3.)
        # With axial drift, replace part of the old transverse lever by restoring grasp centre.
        bias=ramp((self.angle-27.)/4.)*(1.-ramp((self.angle-42.)/5.))*ramp((self.contact_z-2.37)/.9)*low
        self.bias_mm=slew(self.bias_mm,nudge*bias,2.)
        if self.seen is None and max(abs(self.advance_mm),abs(self.bias_mm))>1e-6:self.seen=self.k-self.start
        return base
    def tweak(self,phase,p,R,a):
        p,R=super().tweak(phase,p,R,a)
        if phase in ('open','hold')and (self.advance_mm or self.bias_mm):
            p=p+.001*(self.advance_mm*np.r_[self._robot_t,0.]+self.bias_mm*R[:,1])
        return p,R
    def finalize(self,r,flag):
        r=super().finalize(r,flag)
        r['drive_feedback']=dict(first=self.seen,samples=np.round(self.delta,5).tolist())
        return r
MODES={'terminal':('joint1',48.,1.60,0.),'lastarc':('joint1',37.,2.20,0.),
       'restored':('joint3',24.,1.65,1.20),'pull':('joint3',22.,2.25,0.),
       'support':('joint3',25.,1.35,2.1)}
def build():
    def group(i,p):
        return [dict(getold('pull60',i,p,g)['case'],group='drive'+k,arc=[b,h,d],parent=g)for k,(g,b,h,d)in MODES.items()]
    # All agree with the frozen parents until angular window is entered. Use early exits as negative controls.
    return dict(driveA=group(906,'sustain')+group(908,'release')+group(908,'sustain'),
                driveB=sum([group(i,'sustain')for i in (901,902,903,904,905,907)],[]),
                driveC=sum([group(i,p)for i in [906,908]for p in ('quiet','reverse')]+[group(906,'release')],[]))
def check(r):
    commoncheck(r)
    parent=getold('pull60',r['env'],r['profile'],r['case']['parent'])
    if r['drive_feedback']['first']is None:
        assert r['digest']==parent['digest']and r['physical_sha']==parent['physical_sha']
if __name__=='__main__':lane('drive',Arc,build(),['drive'],4,check)
