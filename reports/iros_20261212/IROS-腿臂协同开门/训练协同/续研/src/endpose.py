"""D002: verify estimated clearance both at historical posture and settled target before committing a return."""
from clear_view import MarginGuard,Margin,smooth_path
from recovery_logic import S
import numpy as np
class ForecastGuard(MarginGuard):
 def choose(self,s):
  self.view_count=sum(x.measured for x in self.records[:-1])
  self.predicted=None
  for i in range(len(self.records)-2,-1,-1):
   r=self.records[i]
   if not r.measured or s.tick-r.tick<5:continue
   at_target=float(np.linalg.norm(self.fk(self.angles(r.target))-s.handle))
   req=max(.105 if self.side=='pull' else .1015,s.tcp+.008)
   if min(r.clearance,at_target)<req:continue
   path=smooth_path(self.records[i:],self.scale[16:22])
   if path:
    self.predicted=at_target;self.source='observed_and_target';return r,path
  return None
 def command(self,s,fit):
  if self.h.state==S.REMEASURE and self.fit_tick is None and self.confirmed is not None and self.confirmed+1==s.tick:
   self.fit_tick=self.confirmed
  return super().command(s,fit)
class Forecast(Margin):
 def __init__(self,w,s,mode,fault):
  super().__init__(w,s,mode,fault)
  self.g=ForecastGuard(mode,self.mp,self.nav.obs.nav.coefs,lambda q:self.nav.wrist.pose(q)[0],side=s['side'])
  self.g.direct_clearance=0.
 def report(self):
  return dict(**super().report(),predicted_at_target_m=getattr(self.g,'predicted',None))
def build(w,s,job):return Forecast(w,s,job['mode'],job['fault'])
