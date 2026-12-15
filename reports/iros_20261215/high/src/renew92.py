"""Force relief if the measured grip is drifting. No change to judge, torque or limits."""
from smooth92 import *
NEXT=CHAIN+['src/renew92.py']
class Renew(Smooth):
    step0=-1;contact_z=0.;count=0;depth=0.;opening_delta=0.;duration=0.;bend=0.
    def observe(self,m,d,t,q,v,target,phase,c):
        super().observe(m,d,t,q,v,target,phase,c)
        if phase=='open':
            # Known handle and robot FK. Last completed step, never future ground truth.
            self.contact_z=float((d.site_xpos[self.hand]-d.site_xpos[self.tcp])@d.site_xmat[self.tcp].reshape(3,3)[:,2])*1000
    def goal(self,phase,xy,yaw,theta,goal):
        desired=super().goal(phase,xy,yaw,theta,goal)
        o=self.opt
        if phase!='open' or not o.get('renew'):return desired
        if self.step0<0 and self.contact_z>=o['renew'] and theta<goal-1. and self.count<16:
            self.count+=1;self.step0=self.k
        if self.step0>=0:
            dt=(self.k-self.step0)*.002
            s=o.get('half',.45)
            f=ramp(dt/s)*(1-ramp((dt-s-.2)/s))
            self.depth=o.get('recover',4.)*f
            self.opening_delta=o.get('relax',6.)*ramp((dt-.05)/s)*(1-ramp((dt-s-.07)/(s*.65)))
            self.duration+=.002
            if dt>=2*s+.45:self.step0=-1;self.depth=self.opening_delta=0.
        return desired
    def tweak(self,phase,p,R,a):
        p,R=super().tweak(phase,p,R,a)
        if self.depth and phase=='open':p=p+.001*self.depth*R[:,2]
        return p,R
    def step(self,m,d):
        if self.opening_delta and self.phase=='open':
            d.ctrl[22]+=self.opening_delta*.0005
        super().step(m,d)
    def finalize(self,row,flag):
        r=super().finalize(row,flag)
        r.update(refresh_count=self.count,refresh_secs=self.duration)
        return r
def pairs(name,variants):
    trials=[task(k,i,o) for k,o in variants.items() for i in (92,93)]
    return test(name,trials,NEXT[len(SOURCES):])
if __name__=='__main__':
    with restrict():
        boot(Renew)
        common=dict(interp=5,renew=2.7)
        pairs('renew',{'relax1':dict(common,recover=4.,relax=5.),'relax2':dict(common,recover=5.5,relax=8.),
         'relax3':dict(common,recover=6.,relax=11.,half=.42),'relax4':dict(common,recover=4.8,relax=9.,half=.3),
         'relax5':dict(common,recover=6.,relax=0.),'relax6':dict(common,recover=5.,relax=7.,half=.55,pinch=5.)})

