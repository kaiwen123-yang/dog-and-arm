"""Opening prototype: use achieved motion and measured signed slip to arbitrate traction vs recovery."""
from allocation import Allocation
from reseat import ramp,slew
import numpy as np,math
class Recovery(Allocation):
    def __init__(self,c):
        super().__init__(c)
        self.rc=c['recovery']
        self.phase_gain=self.transport=self.side_mm=self.closure=self.retreat=0.
        self.contact_history=[]
        self.risk_peak=0.
        self.arc_vel=0.
        self.state_at=None
        self.trigger=None
        self.peaktravel=0.
        self.jaw=0.
        self.last_force=0.
        self.axis_bias=0.
        self.achieved=0.
        self.catch=0.
    def observe(self,m,d,t,q,v,target,phase,c):
        super().observe(m,d,t,q,v,target,phase,c)
        if phase!='open':return
        k=self.k-1-self.start
        if (self.k-1)%10==0:
            x=self.ctrl.log[-1]
            self.last_force+=.35*(float(np.linalg.norm(x[40:43]))-self.last_force)
        self.peaktravel=max(self.peaktravel,self.angle)
        self.arc_vel+=.008*(self._speed_now-self.arc_vel)
        if k%50==0:
            self.contact_history.append([k,self.angle,self.arc_vel,self.contact_z,self.err,self.last_force,self.phase_gain,self.transport,self.side_mm,self.jaw,self.axis_bias,self._conflict,self.depth])
    def goal(self,phase,xy,yaw,theta,goal):
        if phase=='open' and self.old_z is not None:self._late_depth()
        moved=super().goal(phase,xy,yaw,theta,goal)
        if not self._pull or self.old_z is None:return moved
        a=self.rc
        if phase!='open':
            self.jaw=slew(self.jaw,0.,4.)
            self.phase_gain=slew(self.phase_gain,0.,2.)
            self.axis_bias=slew(self.axis_bias,0.,4.)
            return moved
        # No slot, true torque, scheduled onset, switch time or solver force enters this law.
        t=self.tm
        z=self.contact_z+.16*np.clip(self.dz,-6.,7.)
        pressure=ramp((max(self.load_gate,ramp((self.last_force-2.4)/1.55))-.10)/.66)
        blocked=max(self.stall_gate,ramp((.65-self.arc_vel)/1.0))
        early=ramp((t-.60)/.65)
        if self.trigger is None and t>.70 and (self.load_gate>.18 or (z>1.72 and self.arc_vel<1.35) or z>2.20):
            self.trigger=t
        if self.trigger is not None:
            self.phase_gain=slew(self.phase_gain,1.-ramp((self.angle-44.)/11.),2.75)
        exposed=self.phase_gain
        risk=max(ramp((z-2.12)/1.57),ramp((self.err-3.35)/1.06))
        self.risk_peak=max(self.risk_peak,risk)
        # Put a temporary end to forward pull if recovery and traction directly oppose.
        retract=ramp((z-2.12)/1.28)*ramp((self._conflict-.60)/.37)
        if retract>.50:self.catch=1.
        elif z<1.10:self.catch=0.
        if a['mode']=='cycle':retract=max(retract,self.catch)
        late=ramp((self.angle-15.)/10.)*(1.-ramp((self.angle-41.)/11.))
        deficit=np.clip((goal-self.angle)/max(.5,54.-t),.75,3.4)-self.arc_vel
        urgency=ramp((deficit+.05)/1.45)*(1.-ramp((self.last_force-4.15)/.97))
        self.achieved=urgency
        # Guarded incremental hand force generation in the measured tangent frame.
        allow=(1.-ramp((self.err-3.50)/.94))*(1.-self.brake_gate)
        ideal=a['lead']*urgency*allow
        desired=ideal-a['back']*retract
        if z<-.8:desired-=1.8*ramp((-z-.8)/2.)
        self.transport=slew(self.transport,desired,12. if desired<self.transport else 7.)
        # Perpendicular correction along the finger-closure axis. Avoid pushing out of the grasp cone.
        self.side_mm=slew(self.side_mm,a['side']*late*urgency*(1.-ramp((self.err-4.01)/.57)),3.0)
        target=a['pinch']*early*(1.-ramp((self.angle-35.)/14.))
        if a['mode']=='cycle':target-=3.6*retract
        self.jaw=slew(self.jaw,target,7.)
        self.axis_bias=slew(self.axis_bias,a['axis']*retract,9.)
        return moved
    def step(self,m,d):
        if self.jaw and self.phase in ('open','hold'):
            d.ctrl[22]=np.clip(d.ctrl[22]-.0005*self.jaw,.001,.025)
        super().step(m,d)
    def tweak(self,phase,p,R,a):
        nominal=p.copy()
        ref,R=super().tweak(phase,p,R,a)
        g=self.phase_gain
        if phase not in ('open','hold')or not g:return ref,R
        tangent=np.r_[self._robot_t,0.]
        extra=.001*(self.transport*tangent-self.side_mm*R[:,1]+self.axis_bias*R[:,2])
        if self.rc['mode']=='assist':
            return ref+g*extra,R
        # Smooth transition out of the damped periodic axial corrections into direct feedback.
        return ref+g*(nominal+extra-ref),R
    def finalize(self,r,flag):
        r=super().finalize(r,flag)
        r.update(recovery=dict(trigger=self.trigger,peak_risk=self.risk_peak,peak_angle=self.peaktravel,
             trace100=np.round(np.asarray(self.contact_history),5).tolist()))
        return r
PARAM={
 'assist':('assist',.85,0.,1.65,1.25,.4),
 'follow':('direct',1.4,6.2,2.25,1.7,0.),
 'guard':('direct',.60,7.8,1.50,3.,.7),
 'cycle':('cycle',1.,6.5,2.,2.,.45),
 'float':('direct',.25,8.8,2.6,.0,.0),
 'steady':('direct',1.25,4.1,2.8,2.85,0.)}
def params(name):
    return dict(zip(['mode','lead','back','side','pinch','axis'],PARAM[name]))
