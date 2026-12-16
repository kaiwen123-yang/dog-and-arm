"""Signed load accommodation after a continuous grasp. No force truth or event schedule."""
from lanes import *
from recover import Recovery,params
from align import separate
from reseat import ramp,slew
import lanes
class Buffered(Recovery):
    def __init__(self,c):
        super().__init__(c)
        self.seating,self.buffer_gain,self.lat,self.relax=c['buffer']
        self.seat_value=self.seating
        self.fast=0.;self.slow=0.;self.sensed=0.;self.response_trim=0.;self.measured_rate=0.
        self.inhibit=0.;self.lag_time=0.;self.extra_mm=0.;self.prev_gate=None
        self.onsets=[];self.buffer_trace=[]
    def step(self,m,d):
        old=self.opt.get('interp')
        try:
            self.opt['interp']=5
            super().step(m,d)
        finally:
            if old is None:self.opt.pop('interp',None)
            else:self.opt['interp']=old
    def observe(self,m,d,t,q,v,target,phase,c):
        super().observe(m,d,t,q,v,target,phase,c)
        if phase!='open'or (self.k-1)%10:return
        ft=-float(self.ctrl.log[-1][40:42]@self._robot_t)
        self.sensed=ft
        self.fast+=.72*(ft-self.fast)
        self.slow+=.063*(ft-self.slow)
        self.measured_rate+=.42*(self._speed_now-self.measured_rate)
        # Fast rise of the resisting projection and deceleration. The load detector can lag by >200 ms.
        signal=max(ramp((self.fast-2.20)/1.25),ramp((self.slow-self.fast-.30)/1.2)*ramp((self.err-3.45)/1.1))
        self.inhibit=max(signal,self.inhibit*.85)
        if self.inhibit>.50 and not self.prev_gate:self.onsets.append(self.tm)
        self.prev_gate=self.inhibit>.50
        if (self.k-1)%50==0:self.buffer_trace.append([self.tm,self.angle,self.fast,self.slow,self.measured_rate,self.inhibit,self.response_trim,self.seat_value,self.extra_mm])
    def goal(self,phase,xy,yaw,theta,goal):
        out=super().goal(phase,xy,yaw,theta,goal)
        if phase=='open' and self.old_z is not None:
            self.seat_value=slew(self.seat_value,self.seating*(1.-ramp((self.tm-.4)/2.8)),1.5)
            early=1.-ramp((self.angle-24.)/10.)
            unload=self.inhibit*early*ramp((self.tm-.4)/.8)
            self.response_trim=slew(self.response_trim,self.buffer_gain*unload,21. if unload>.30 else 5.)
            # Separate progress recovery after lag from the early shear transient.
            slow=abs(self.arc_vel)<.47 and self.err<4.55 and self.fast<2.38 and self.tm>1.65
            self.lag_time=max(0.,min(2.2,self.lag_time+(.002 if slow else -.0014)))
            self.extra_mm=slew(self.extra_mm,self.relax*ramp((self.lag_time-.42)/1.25)*(1.-ramp((self.angle-46.)/8.)),2.2)
            self.lateral=slew(getattr(self,'lateral',0.),self.lat*early*ramp((self.tm-.4)/1.3),2.)
        else:
            self.extra_mm=slew(self.extra_mm,0.,5.);self.response_trim=slew(self.response_trim,0.,6.)
        return out
    def tweak(self,phase,p,R,a):
        p,R=super().tweak(phase,p,R,a)
        if phase in ('pregrasp','approach_arm','grasp'):return p+.001*self.seating*R[:,2],R
        if phase in ('open','hold'):
            p=p+.001*(self.seat_value*R[:,2]+(self.extra_mm-self.response_trim)*np.r_[self._robot_t,0.]+getattr(self,'lateral',0.)*R[:,1])
        return p,R
    def finalize(self,r,flag):
        r=super().finalize(r,flag);r['buffered']=dict(first=self.onsets,trace=np.round(self.buffer_trace,5).tolist())
        return r
DESIGN=[[1.1,2.4,0.,2.6],[1.85,2.4,0.,2.6],[2.5,2.4,0.,2.6],[1.85,3.3,-1.,3.45],[1.85,1.45,.8,3.45],[.0,2.25,-1.35,2.6]]
def mk(c,j):
    return dict(c,hand='depth',group='buffer'+str(j),recovery=params('steady'),buffer=DESIGN[j])
def panels():
    d={}
    for nm,items in [('bufferA',[(908,'sustain'),(906,'sustain'),(908,'release')]),
             ('bufferB',[(i,'sustain')for i in (904,903,905,901,902,907)]),
             ('bufferC',[(i,p)for i in [906,908]for p in ('quiet','reverse')]+[(906,'release')])]:
        d[nm]=[mk(getold('pull60',i,p)['case'],j)for i,p in items for j in range(len(DESIGN))]
    return d
def check(r):
    b=getold('pull60',r['env'],r['profile'])
    assert r['initial']==b['initial']and r['case']['env']==b['case']['env']
    assert sha((ROOT/'decisions'/(r['id']+'.npz')).read_bytes())==r['decision_sha']
if __name__=='__main__':
    lanes.compare=separate
    lane('buffer',Buffered,panels(),['align','recover','buffer'],5,check)
