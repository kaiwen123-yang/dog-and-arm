"""Second development generation. Preserve pre-registered primary matrix and P6 judge.
Separate low-rate grip preparation, axial protection and the body motion permit.
"""
from allocation import Allocation, SCALE
from reseat import ramp,slew
import math,numpy as np
class Compliant(Allocation):
    def __init__(self,c):
        super().__init__(c)
        self.generation=c['generation']
        self.extra_close=0.;self.trim_peak=0.;self.highest=0.;self.returning=0.
        self.acquired=0.;self.relief=0.;self.since=-10.;self.activation=None
        self.yielding=0.;self.blend=0.;self.releases=0
        self.gatehistory=[]
        self.limited=False
    def goal(self,phase,xy,yaw,theta,goal):
        # Use the previous measured state, never the programmed disturbance onset.
        if phase=='open' and self.old_z is not None and self.decision and not self.latched:
            if self.tm>4.5 and self.low_at is None and self.angle<42. and self.contact_z>=1.65:
                self.latched=True;self.time_at_entry=self.tm;self.depth_at_entry=self.contact_z
                self.opt.update(self.c['adjust']['high'])
        target=super().goal(phase,xy,yaw,theta,goal)
        if self.old_z is None:return target
        grip=0.
        if self.generation!='continuous' and phase=='open':
            # When extra resistance persists, use the unused finger command reserve.
            # Additional closure is removed gradually on release, off-axis regrip and late in the arc.
            if self.load_gate>.25 and self.activation is None:self.activation=self.tm
            self.highest=max(self.highest,self.angle)
            self.returning=max(self.returning,self.highest-self.angle)
            warning=ramp((self.z_forecast-1.8)/1.35)
            threat=max(self.load_gate,.66*warning)
            self.acquired=slew(self.acquired,threat,4.0 if threat>self.acquired else .95)
            grip=1.15*self.acquired*(1.-ramp((self.angle-25.)/11.))*(1.-ramp(self.depth/2.3))
            # Preserve a limited catch, avoid driving the door back against the closed stop.
            lost=max(0.,self.highest-self.angle)
            motion=ramp((lost-.6)/2.5)*ramp((3.1-self.contact_z)/.85)
            self.relief=slew(self.relief,motion*.55,1.25)
            if self.brake_gate>.35:self.releases+=1
        self.extra_close=slew(self.extra_close,grip,2.35)
        self.trim_peak=max(self.trim_peak,self.extra_close)
        return target
    def step(self,m,d):
        if self.phase=='open' and self.extra_close>0:
            # Final command drives one finger; total width correction split across mirrored fingers.
            d.ctrl[22]=max(.001,float(d.ctrl[22]-.0005*self.extra_close))
        super().step(m,d)
    def tweak(self,phase,p,R,a):
        p,R=super().tweak(phase,p,R,a)
        if phase=='open' and self.relief>0 and self._hx>0:
            p-=.001*min(self.relief,self._hx)*R[:,2]
        return p,R
    def observe(self,m,d,t,q,v,target,phase,c):
        old=len(self.logB)
        super().observe(m,d,t,q,v,target,phase,c)
        if phase!='open' or len(self.logB)==old:return
        if self.generation=='guarded':
            # Delay large relative motion until the handle is moving or a direction reserve is small.
            # Use actual FK progress (not remaining time/condition), with braking and slip proxies.
            obs=self.logB[-1]
            margin=float(np.minimum(q[23:29]-self.limits[:,0],self.limits[:,1]-q[23:29]).min())
            progress=ramp((math.degrees(self.buffer)-6.)/18.)
            urgency=max(progress,ramp((.27-margin)/.17))
            conflict=ramp((-obs[13]-.78)/.21)*ramp((self.z_forecast-1.45)/1.5)
            permit=urgency*(1.-.85*conflict)*(1.-.94*self.brake_gate)
            goal=np.clip(self.u,-SCALE,SCALE)
            # Penalize reversal dither via the measured progress envelope, retain 1.5 cm terminal reserve.
            allowed=min(.068,.072*ramp(max(0.,math.degrees(self.buffer))/52.))
            if self.x_cmd[0]<=-allowed:goal[0]=max(0.,goal[0])
            self.blend+=max(-.5,min(.20,permit-self.blend))
            self.u[:]=goal*self.blend
            obs[15:19]=self.u.tolist()
        self.gatehistory.append((self.extra_close,self.relief,self.blend))
    def finalize(self,r,flag):
        r=super().finalize(r,flag)
        a=np.asarray(self.gatehistory)
        r['second_generation']=dict(mode=self.generation,extra_width_mm=self.trim_peak,load_start=self.activation,
             rollback_deg=self.returning,brake_ticks=self.releases,peak_feedback=a.max(0).tolist() if len(a) else [])
        return r
