"""D002 pull-only exploratory pacing by encoder reaction. No force labels or load index in policy."""
from clamp import *
from effort_dynamic import EffortObserver
from collections import deque
class Cadence(Regular):
 def __init__(self,w,s):
  super().__init__(w,s,dict(pull=[3.35,5.9,2.35]))
  self.observer=EffortObserver();self.observed=deque(maxlen=5)
  self.channel=0.;self.evidence=None;self.edited=None;self.adapt=False
 def adjust(self):
  # Nothing changes before the current cursor. Map subsequent samples along the same RZ path.
  cur=self.nav.obs.cursor;stop=int(np.flatnonzero(self.nav.phases==6)[0])-28
  c=float(cur);idx=[]
  while c<stop:
   idx.append(c);p=min(1.,(c-cur)/57.,(stop-c)/55.)
   c+=1.+.8*p*p*(3-2*p)
  k=np.r_[np.arange(cur),idx,np.arange(stop,len(self.nav.phases))]
  a=k.astype(int);b=np.minimum(a+1,len(self.nav.phases)-1);f=(k-a)[:,None]
  def mix(z):return ((1.-f)*z[a]+f*z[b]).astype(z.dtype)
  self.ref=mix(self.ref);self.ref[:,3:7]/=np.linalg.norm(self.ref[:,3:7],axis=1,keepdims=True)
  self.nav.ref=mix(self.nav.ref);self.nav.phases=self.nav.phases[a].copy();self.timeline=np.interp(k,np.arange(len(self.timeline)),self.timeline)
  self.end=int(np.flatnonzero(self.nav.phases==7)[0]);self.fade=int(np.flatnonzero(self.nav.phases>=8)[0])
  self.adapt=True
 def act(self,a):
  if self.sw is not None and self.clock-self.sw<=45:
   r=self.observer.step(a['p'],a['prev'],self.interp[0])
   if r is not None:
    self.observed.append(r['force'])
    self.channel=float(np.linalg.norm(np.mean(self.observed,axis=0)))
   if self.clock-self.sw==45 and len(self.observed)==5:
    self.edited=self.clock;self.evidence=self.channel
    if 2.45<=self.channel<=3.55:self.adjust()
  return super().act(a)
 def diag(self):return [*super().diag(),self.channel,int(self.adapt)]
 def report(self):return dict(super().report(),switch_tick=self.edited,proxy_N=self.evidence,adapted=self.adapt)
def build(w,s,job):return Cadence(w,s)
if __name__=='__main__':
 launch('pace1','F','cadence',dict(), 'Exploratory pull: 45 ticks after template starts opening, use the vector average of five complete, past 20ms force estimates. Only 2.45 to 3.55 N changes clock smoothly, up to x1.8 on top of regular. Distribution-derived D002 thresholds. Reuse baseline and frozen regular for comparison. Not a calibrated classifier or clearance signal.',width=6,files=['effort_proxy.py','effort_dynamic.py'])
