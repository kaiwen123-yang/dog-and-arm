"""Smooth rate profile and box-constrained secondary translation on the same RZ path."""
from tracking import *
def timebase(r,side,velocity,accel):
 first=int(np.flatnonzero(r.nav.phases==4)[0]);last=int(np.flatnonzero(r.nav.phases==6)[0])-1
 a=first+30;angles=[]
 for j in range(a,last+1):
  d=r.data;d.qpos[:]=r.ref[j];d.qpos[r.ik.q]=r.off+r.scale*r.nav.ref[j,2:8]
  mj.mj_kinematics(r.ik.m,d)
  h=d.site_xpos[r.ik.site]-[1.5,-.425,.85]
  angles.append(np.rad2deg(np.arctan2(h[1],h[0])-np.arctan2(.724,-.095 if side=='pull' else .095)))
 z=np.maximum.accumulate(angles);end=a+int(np.flatnonzero(z>=z[-1]-.015)[0])
 z=z[:end-a+1];length=z[-1]-z[0]
 # A symmetric trapezoid in the angular speed domain, no hidden plant angle feedback.
 peak=min(velocity,np.sqrt(accel*length));nr=int(np.ceil(peak/accel*50));n0=int(np.ceil((length/peak)*50))+nr
 t=np.arange(n0+1);rates=np.minimum(1.,np.minimum(t,n0-t)/nr)
 progress=np.cumsum(rates);progress=progress/progress[-1]*length+z[0]
 schedule=np.interp(progress,z,np.arange(a,end+1))
 schedule[0]=a;schedule[-1]=end
 k=np.r_[np.arange(a),schedule,np.arange(end+1,len(r.nav.phases))]
 lo=np.floor(k).astype(int);hi=np.minimum(lo+1,len(r.nav.phases)-1);f=(k-lo)[:,None]
 def interp(d):return ((1-f)*d[lo]+f*d[hi]).astype(d.dtype)
 r.ref=interp(r.ref);r.ref[:,3:7]/=np.linalg.norm(r.ref[:,3:7],axis=1,keepdims=True)
 r.nav.ref=interp(r.nav.ref);r.nav.phases=r.nav.phases[lo].copy();r.fade=int(np.flatnonzero(r.nav.phases>=8)[0])
 return k
def solve_box(J,v,l,h):
 x=np.zeros(6);free=np.ones(6,dtype=bool)
 for _ in range(6):
  A=J[:,free];d=A.T@np.linalg.solve(A@A.T+1e-5*np.eye(3),v-J@x)
  t=x.copy();t[free]=d
  out=np.maximum(l-t,t-h);out[~free]=-1
  if out.max()<=1e-9:return t
  i=int(out.argmax());x[i]=np.clip(t[i],l[i],h[i]);free[i]=False
 return x
class Arc(RZ):
 def __init__(self,w,s,job):
  super().__init__(w,s)
  self.job=job;self.side=s['side'];self.theory=job[self.side]
  self.timeline=timebase(self,self.side,*self.theory[1:3]) if self.theory[1]>0 else np.arange(len(self.nav.phases))
  self.begin=int(np.flatnonzero(self.nav.phases==3)[0])-70;self.end=int(np.flatnonzero(self.nav.phases==7)[0])
  self.mag=self.theory[0]*.001;self.delta=np.zeros(3);self.ramp=0.;self.max_ang=0.;self.projection=0;self.residual=0.;self.safety=0
  solve=self.ik.solve
  def command(p,r,seed,iterations=10):
   q,pe,ae=solve(p,r,seed,iterations=iterations)
   if self.ramp<=0 or pe>=.002 or ae>=.03:return q,pe,ae
   unit=np.array([r[1,1],-r[0,1],0.]);unit/=max(np.linalg.norm(unit),1e-8)
   if self.side=='push':unit=-unit
   self.delta=self.mag*self.ramp*unit
   m,d=self.ik.m,self.ik.d
   jp=np.zeros((3,m.nv));mj.mj_kinematics(m,d);mj.mj_comPos(m,d);mj.mj_jacSite(m,d,jp,None,self.ik.site)
   J=jp[:,self.ik.v]
   l=np.maximum(self.ik.bounds[:,0],seed-.08)-q;h=np.minimum(self.ik.bounds[:,1],seed+.08)-q
   dq=solve_box(J,self.delta,l,h)
   trial=q+dq;self.projection+=int(np.any(abs(trial-seed)>.0799999))
   d.qpos[self.ik.q]=trial;mj.mj_kinematics(m,d)
   err=float(np.linalg.norm(d.site_xpos[self.ik.site]-p-self.delta))
   rot=float(Rotation.from_matrix(r@d.site_xmat[self.ik.site].reshape(3,3).T).magnitude())
   self.max_ang=max(self.max_ang,rot);self.residual=max(self.residual,err)
   if err>=.002 or rot>=.03:
    self.safety+=1;return q,pe,ae
   return trial,err,rot
  self.ik.solve=command
 def act(self,a):
  c=self.nav.obs.cursor;self.pre=self.timeline[c]
  ramp=max(0.,min(1.,(c-self.begin)/50.,(self.end+55-c)/55.))
  self.ramp=ramp*ramp*(3-2*ramp);self.delta=np.zeros(3)
  return super().act(a)
 def diag(self):return [self.pre,self.ramp,*self.delta,self.max_ang,self.residual,self.safety]
 def report(self):return dict(projection=self.projection,skip=self.safety,peak_trial_rot=self.max_ang,max_err=self.residual)
def build(w,s,job):return Arc(w,s,job)
if __name__=='__main__':
 pair('arc1','arc','A',dict(pull=[3.5,6.3,3.4],push=[3.2,7.5,4.5]),'RZ registration with joint-limit constrained correction along finger pad. Template time resampled in nominal angle space. [mm, deg/s, deg/s^2] for pad offset, peak rate, slope. No runtime access to hinge state. Same station, jaw/exit envelopes.',width=6)
