"""Common reactive controller for pull60. Wait to depart the progress-indexed path until measured motion justifies it."""
from lanes import *
from drive import Arc
from progress import Progress
from reseat import ramp
class Hybrid(Arc,Progress):
    def __init__(self,c):
        super().__init__(c)
        self.departure=None;self.deficit_time=0.;self.assist_start=None
        self.attack=None;self.history_clock=-1000;self.micros=[]
        self.adjust_jaw=self.adjust_axial=0.;self.arm_mode='normal'
        self.dip=0.;self.max_progress=0.;self.last_rate=0.;self.widen=0.
    def goal(self,phase,xy,yaw,theta,goal):
        if phase=='open' and self.old_z is not None:
            self.max_progress=max(self.max_progress,self.angle)
            # No access to clock of external events. Sum only time both lagging and not rolling back fast.
            stop=self.tm>1.7 and -.40<self.pace<.43 and self.err>2.75 and self.angle>1.5
            self.deficit_time=max(0.,self.deficit_time+(.002 if stop else -.003))
            if self.c['adapt']and not self.optim and self.deficit_time>1.05:
                self.departure=[self.tm,self.angle,self.pace,self.err,self.contact_z]
                self.optim=True
                self.x_cmd[:]=[self.refpoint,0.,.002*self.bump,math.radians(.15)*self.bump]
                self.v_cmd[:]=[np.clip(self.vff,-.009,.009),0.,0.,0.]
                self.u[:]=self.v_cmd
        dst=super().goal(phase,xy,yaw,theta,goal)
        self.adjust_jaw=self.adjust_axial=0.
        if phase!='open' or self.old_z is None:return dst
        mag,relax,half=self.c['pulse']
        if mag and self.attack is None and self.k>self.history_clock+135 and self.angle<26. and self.tm>1.25:
            if self.z_forecast>2.75 and self.dz>.18 and (self.pace<-.25 or self.load_gate>.2) and self.force_n<4.9:
                self.attack=self.k;self.micros.append([self.k-self.start,self.angle,self.contact_z,self.err,self.force_n])
        if self.attack is not None:
            t=(self.k-self.attack)*.002
            # Restore relative grasp depth within one short interval. Re-clamp before resuming traction.
            self.adjust_axial=mag*ramp(t/half)*(1.-ramp((t-half-.085)/.26))
            self.adjust_jaw=relax*ramp(t/.055)*(1.-ramp((t-half+.015)/.085))
            if t>=half+.345:self.attack=None;self.history_clock=self.k
        return dst
    def step(self,m,d):
        if self.adjust_jaw:d.ctrl[22]+=self.adjust_jaw*.0005
        super().step(m,d)
    def tweak(self,phase,p,R,a):
        p,R=super().tweak(phase,p,R,a)
        if phase=='open'and self.adjust_axial:p=p+.001*self.adjust_axial*R[:,2]
        return p,R
    def finalize(self,r,flag):
        r=super().finalize(r,flag)
        r['handoff_to_allocator']=self.departure;r['recenter_attempts']=self.micros
        return r
OPTIONS=[(0.,0.,.15),(2.8,3.8,.135),(4.,5.5,.12),(5.7,6.,.16),(3.,1.,.21)]
def entry(c,j):
    return dict(c,group='join'+str(j),progress=True,authority='full',body='fixed',posture=True,wheels=True,
               hand='proposed',arc=[37.,2.2,0.],adapt=True,pulse=list(OPTIONS[j]))
def trial(i,p,j):return entry(getold('pull60',i,p)['case'],j)
def checks(r):
    commoncheck(r)
    if r['handoff_to_allocator']is None and not r['recenter_attempts']and r['drive_feedback']['first']is None:
        a=getold('pull60',r['env'],r['profile'],'joint1')
        assert r['digest']==a['digest']
def design():
    return {name:[trial(i,p,j)for i,p in pairs for j in range(len(OPTIONS))]for name,pairs in [
        ('joinA',[(908,'sustain'),(906,'sustain'),(908,'release')]),
        ('joinB',[(i,'sustain')for i in [903,905,904,902,901,907]]),
        ('joinC',[(i,p)for i in [906,908]for p in ['quiet','reverse']]+[(906,'release')])]}
if __name__=='__main__':lane('join',Hybrid,design(),['drive','progress','combined_pull'],4,checks)
