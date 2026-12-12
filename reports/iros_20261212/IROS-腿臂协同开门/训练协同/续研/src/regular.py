"""Continuous nominal-seeded IK correction without a discrete offset on/off transition near a singularity."""
from arc import *
def bound_lsq(A,b,l,h,weight):
 x=np.zeros(6);free=np.ones(6,dtype=bool)
 for i in range(6):
  B=A[:,free]
  z=x.copy();z[free]=np.linalg.solve(B.T@B+weight*np.eye(B.shape[1]),B.T@(b-A@x))
  viol=np.maximum(l-z,z-h);viol[~free]=-1
  if viol.max()<=1e-12:return z
  k=viol.argmax();free[k]=False;x[k]=np.clip(z[k],l[k],h[k])
 return x
class Regular(Arc):
 def __init__(self,w,s,job):
  super().__init__(w,s,job)
  old=self.ik.solve
  def command(p,r,seed,iterations=10):
   if self.ramp<=0:return old(p,r,seed,iterations=iterations)
   unit=np.array([r[1,1],-r[0,1],0.]);unit/=max(np.linalg.norm(unit),1e-8)
   if self.side=='push':unit=-unit
   self.delta=self.mag*self.ramp*unit
   m,d=self.ik.m,self.ik.d;idx=self.ik.q;col=self.ik.v
   weight=.0175**2;wr=.027
   l=np.maximum(self.ik.bounds[:,0]-seed,-.08);h=np.minimum(self.ik.bounds[:,1]-seed,.08)
   jp=np.zeros((3,m.nv));jr=np.zeros_like(jp);q=seed.copy()
   for i in range(4):
    d.qpos[idx]=q;mj.mj_kinematics(m,d);mj.mj_comPos(m,d);mj.mj_jacSite(m,d,jp,jr,self.ik.site)
    er=p+self.delta-d.site_xpos[self.ik.site]
    rot=Rotation.from_matrix(r@d.site_xmat[self.ik.site].reshape(3,3).T).as_rotvec()
    J=np.vstack((jp[:,col],wr*jr[:,col]))
    dq=bound_lsq(J,np.r_[er,wr*rot]+J@(q-seed),l,h,weight)
    q=seed+dq
   d.qpos[idx]=q;mj.mj_kinematics(m,d)
   err=float(np.linalg.norm(d.site_xpos[self.ik.site]-p-self.delta))
   rot=float(Rotation.from_matrix(r@d.site_xmat[self.ik.site].reshape(3,3).T).magnitude())
   self.max_ang=max(self.max_ang,rot);self.residual=max(self.residual,err)
   self.projection+=int(np.max(abs(q-seed))>.079999)
   if err>=.002 or rot>=.03:self.safety+=1
   return q,err,rot
  self.ik.solve=command
def build(w,s,job):return Regular(w,s,job)
if __name__=='__main__':
 pair('reg1','regular','K',dict(pull=[3.35,5.9,2.35],push=[3.65,8.4,5.5]),'Nominal-seeded IK jointly optimizing wrist translation and orientation under correction and joint bounds, retained RZ rejection. Nominal-angle resampling. No change to body, grip targets, load constraints or parking.',width=6,files=['arc.py'])
