"""D002 extra clearance margin and live depth check, no change to jaw/velocity or timing gates."""
from recovery_smooth import Smooth,SmoothGuard,smooth_path
from recovery_logic import S
import numpy as np
class MarginGuard(SmoothGuard):
 def choose(self,s):
  self.view_count=sum(v.measured for v in self.records[:-1])
  # Require 6 / 3 mm above the 100mm minimum to cover pose drift before remeasurement.
  need=max(.106 if self.side=='pull' else .103,s.tcp+.008)
  for i in range(len(self.records)-2,-1,-1):
   r=self.records[i]
   if not r.measured or r.clearance<need or s.tick-r.tick<5:continue
   path=smooth_path(self.records[i:],self.scale[16:22])
   if path:
    self.source='observed_margin';return r,path
  return None
 def command(self,s,fit):
  if self.recovery and self.path is not None and (not self.path or (len(self.path)==1 and self.pending is not None)) and s.stamp is not None:
   if not fit or self.direct_clearance<max(.100,self.records[-1].clearance+.005):s.tracking=False
  return super().command(s,fit)
class Margin(Smooth):
 def __init__(self,w,s,mode,fault):
  super().__init__(w,s,mode,fault)
  self.g=MarginGuard(mode,self.mp,self.nav.obs.nav.coefs,lambda q:self.nav.wrist.pose(q)[0],side=s['side'])
  self.g.direct_clearance=0.
 def _measure(self,a,e,k):
  fit,agree,delta=super()._measure(a,e,k)
  if a['image'] is not None:self.g.direct_clearance=float(np.linalg.norm(self.g.fk(a['p'][16:22])-fit[3:])) if agree else 0.
  return fit,agree,delta
def build(w,s,job):return Margin(w,s,job['mode'],job.get('fault'))
