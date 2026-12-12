"""Test pad-centred registration and loaded timing. Only on-board RZ inputs. Fixed operator and station."""
from tracking import *
def warp(r,speed):
 q=r.nav.phases
 first,last=np.flatnonzero(q==4)[[0,-1]]
 # Keep first 20 frames unchanged during convergence of the commanded jaw.
 idx=[];cur=float(first+20)
 while cur<last:
  idx.append(cur)
  u=np.clip(min((cur-first-20)/75.,(last-cur)/75.),0.,1.)
  cur+=1+(speed-1)*u*u*(3-2*u)
 k=np.r_[np.arange(first+20),idx,np.arange(last,len(q))]
 lo=np.floor(k).astype(int);hi=np.minimum(lo+1,len(q)-1);frac=(k-lo)[:,None]
 def interp(a):return ((1.-frac)*a[lo]+frac*a[hi]).astype(a.dtype)
 r.ref=interp(r.ref);r.ref[:,3:7]/=np.linalg.norm(r.ref[:,3:7],axis=1,keepdims=True)
 r.nav.ref=interp(r.nav.ref);r.nav.phases=q[lo].copy()
 r.fade=int(np.flatnonzero(r.nav.phases>=8)[0])
 return k
class Pad(RZ):
 def __init__(self,w,s,job):
  super().__init__(w,s)
  self.job=job;self.side=s['side']
  self.timeline=warp(self,float(job['speed'])) if job['speed']!=1 else np.arange(len(self.nav.phases))
  self.begin=int(np.flatnonzero(self.nav.phases==3)[0])-70;self.end=int(np.flatnonzero(self.nav.phases==7)[0])
  self.mag=float(job[self.side])*.001
  self.shift=np.zeros(3);self.ramp=0.;self.scaled=0;self.skip=0
  solve=self.ik.solve
  def command(p,r,seed,iterations=10):
   q,pe,ae=solve(p,r,seed,iterations=iterations)
   if self.ramp<=0 or pe>=.002 or ae>=.03:return q,pe,ae
   unit=np.array([r[1,1],-r[0,1],0.]);unit/=max(np.linalg.norm(unit),1e-8)
   if self.side=='push':unit=-unit
   delta=self.mag*self.ramp*unit
   m,d=self.ik.m,self.ik.d
   jp=np.zeros((3,m.nv));mj.mj_kinematics(m,d);mj.mj_comPos(m,d);mj.mj_jacSite(m,d,jp,None,self.ik.site)
   J=jp[:,self.ik.v];dq=J.T@np.linalg.solve(J@J.T+1e-5*np.eye(3),delta)
   for scale in (1.,.75,.5,.25):
    trial=q+scale*dq
    if np.any(trial<self.ik.bounds[:,0]) or np.any(trial>self.ik.bounds[:,1]) or np.max(abs(trial-seed))>.08:continue
    d.qpos[self.ik.q]=trial;mj.mj_kinematics(m,d)
    err=np.linalg.norm(d.site_xpos[self.ik.site]-p-scale*delta)
    rot=Rotation.from_matrix(r@d.site_xmat[self.ik.site].reshape(3,3).T).magnitude()
    if err<.002 and rot<.03:
     self.shift=scale*delta;self.scaled+=int(scale<1)
     return trial,err,rot
   self.skip+=1;return q,pe,ae
  self.ik.solve=command
 def act(self,a):
  c=self.nav.obs.cursor;self.pre=self.timeline[c]
  ramp=max(0.,min(1.,(c-self.begin)/50.,(self.end+55-c)/55.))
  self.ramp=ramp*ramp*(3-2*ramp);self.shift=np.zeros(3)
  return super().act(a)
 def diag(self):return [self.pre,self.ramp,*self.shift]
 def report(self):return dict(scaled=self.scaled,skip=self.skip,preposition_mm=self.mag*1000,speed=self.job['speed'])
def build(w,s,job):return Pad(w,s,job)
if __name__=='__main__':
 pair('pad1','pad_track','P',dict(pull=3.,push=2.6,speed=2.8),'G reference. Damped arm Jacobian applies horizontal pad displacement, pose and rate constraints retained. Template clock increased up to 2.8x during opening only. Paired development intervention, no extra scoring budget or base motion.',width=6)
