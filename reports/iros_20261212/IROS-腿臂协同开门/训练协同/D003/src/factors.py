"""D003: same measured inputs for all seven arms. ctrl never sees job identities or load."""
from regular import Regular
from geo_rz import estimate_base
from effort_dynamic import integrated
from effort_proxy import OFF,SCALE,tcp_jacobian
from collections import deque
import numpy as np
ORDER=['A','B','C','AB','AC','BC','ABC']
PARAM=dict(start_first=10,start_join=105,start_delay_ticks=6.0,feedback_begin=49,
           max_displacement_m=.0026,step_m=.00005,decay_ticks=54,
           terminal_span=125,terminal_flat=.75,hold_tail=31,history=5)
def fade(z):
 z=min(1.,max(0.,float(z)))
 return z*z*z*(10.+z*(-15.+6.*z))
def retime(x,lo,hi):
 # inside the deceleration interval; keep the original clock, terminal target and following hold
 z=(x-lo)/(hi-lo)
 return x+(hi-x)*fade(z/PARAM['terminal_flat'])
class Modified(Regular):
 def __init__(self,w,s,flags,pull,push):
  super().__init__(w,s,dict(pull=pull,push=push))
  self.active=flags if s['side']=='pull' else ''
  ph=self.nav.phases
  self.begin4=int(np.flatnonzero(ph==4)[0]);self.begin6=int(np.flatnonzero(ph==6)[0])
  self.finish=self.begin6-PARAM['hold_tail'];self.decel=self.finish-PARAM['terminal_span']
  assert self.decel>self.begin4+105
  self.actor_ref=self.nav.ref.copy();self.nominal=self.ref.copy()
  self.map=np.arange(len(ph),dtype=float)
  if 'C' in self.active:
   for j in range(self.decel+1,self.finish):
    self.map[j]=retime(j,self.decel,self.finish)
  # A smooth initial retiming is armed only after a stable measured jaw. The jaw and base are never resampled.
  self.jaw_ticks=0;self.armed_a=False
  self.last_p=None;self.last_u=None;self.reactions=deque(maxlen=5);self.disp=0.
  self.force=0.;self.trend=0.;self.lag=0.;self.progress=0.;self.shift=np.zeros(3)
  self.first=dict(A=None,B=None,C=None);self.ticks=dict(A=0,B=0,C=0)
  old=self.ik.solve
  def apply(p,r,seed,iterations=10):
   if self.disp!=0:
    radius=p[:2]-np.array([1.5,-.425])
    self.shift=self.disp*np.r_[-radius[1],radius[0],0.]/max(1e-9,np.linalg.norm(radius))
    p=p+self.shift
   return old(p,r,seed,iterations=iterations)
  self.ik.solve=apply
 def register(self,flag):
  if self.first[flag] is None:self.first[flag]=self.clock
  self.ticks[flag]+=1
 def observe(self,a,j,t):
  p=a['p'].astype(float);u=a['prev'][16:22].astype(float)
  if t>=0 and j<self.begin6 and self.last_p is not None and 'B' in self.active:
   z=self.last_p
   _,f,_=integrated(z[16:22],z[39:45],z[49:52],p[16:22],p[39:45],p[49:52],self.last_u,u,self.interp[0])
   self.reactions.append(f.copy())
   if len(self.reactions)==5 and self.est.estimate is not None:
    R,x=estimate_base(p,self.station,self.yaw,self.est.estimate)
    tcp=tcp_jacobian(p[16:22])[0]
    prev=tcp_jacobian(OFF+SCALE*u)[0]
    radial=(x+R@tcp)[:2]-np.array([1.5,-.425])
    tangent=R.T@np.r_[-radial[1],radial[0],0.]/max(np.linalg.norm(radial),1e-8)
    tr=-np.stack(self.reactions)@tangent
    self.force=float(tr.mean())
    self.trend=float(tr[-2:].mean()-tr[:2].mean())
    self.lag=float((prev-tcp)@tangent)
    # A short-memory endpoint load/lag term (not impulse). Only bounded tangential translation enters IK.
    f_gain=np.clip((self.force-.75)/2.25,0.,1.)
    follow=np.clip((self.lag-.00035)/.0035,0.,1.)
    growth=np.clip(self.trend,-.5,.5)
    gate=fade((t-PARAM['feedback_begin'])/34)*fade((self.finish-j)/PARAM['decay_ticks'])
    self.progress=float(t/(self.finish-self.begin4))
    target=-gate*np.clip(f_gain*(.0011+.0015*follow)+.00055*growth,0.,PARAM['max_displacement_m'])
    self.disp+=float(np.clip(target-self.disp,-PARAM['step_m'],PARAM['step_m']))
    if abs(self.disp)<1e-11:self.disp=0.
    if self.disp:self.register('B')
  else:self.disp=0.
  self.last_p=p.copy();self.last_u=u.copy()
 def act(self,a):
  j=int(self.nav.obs.cursor);t=j-self.begin4
  self.shift=np.zeros(3);self.observe(a,j,t)
  p=a['p'];self.jaw_ticks=(self.jaw_ticks+1 if .012<=p[22]<=.035 and abs(p[45])<.04 else 0)
  if t==PARAM['start_first'] and self.jaw_ticks>=5:self.armed_a=True
  u=float(self.map[j])
  if 'A' in self.active and self.armed_a and PARAM['start_first']<t<PARAM['start_join']:
   x=(t-PARAM['start_first'])/(PARAM['start_join']-PARAM['start_first'])
   u-=PARAM['start_delay_ticks']*np.sin(np.pi*x)**2
   self.register('A')
  if 'C' in self.active and self.decel<j<self.finish:self.register('C')
  if abs(u-j)>1e-10:
   lo=int(u);hi=lo+1;f=u-lo
   self.nav.ref[j,2:8]=(1.-f)*self.actor_ref[lo,2:8]+f*self.actor_ref[hi,2:8]
   self.ref[j]=(1.-f)*self.nominal[lo]+f*self.nominal[hi]
   self.ref[j,3:7]/=np.linalg.norm(self.ref[j,3:7])
  self.index_offset=float(u-j);self.template_elapsed=t
  return super().act(a)
 def diag(self):
  return [self.template_elapsed,self.index_offset,self.disp,self.force,self.trend,self.lag,self.progress,*self.shift,self.jaw_ticks,self.armed_a,self.safety]
 def report(self):return dict(**super().report(),intervention=self.first,duration=self.ticks,begin4=self.begin4,decel=self.decel,finish=self.finish,release=self.begin6,armed_a=bool(self.armed_a))
def build(w,s,job):return Modified(w,s,job['variant'],job['pull'],job['push'])
