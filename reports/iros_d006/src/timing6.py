"""Appendix only. Continuous axial drift determines a bounded lead on the original traction relief."""
import numpy as np
from align6 import Align
from ctrl5 import fade
class Early(Align):
 def configure(self,cfg):
  super().configure(cfg)
  self.last_index=None
  self.trigger_record=None
  self.predicted_lead=0.
  self.rate_index=0.
  self.target_index=342.
 def act(self,a):
  t=self.nav.obs.cursor-self.begin4
  u=t+self.offset5
  scheme=self.settings.get('timing','prior')
  if t>=0 and self.mode6=='axial' and self.relief_clock is None:
   # Before calling Regulator, only completed-cycle state is available.
   rate=1. if self.last_index is None else float(np.clip(u-self.last_index,1.,2.5))
   self.last_index=u
   self.rate_index=rate
   dose=self.integral
   self.predicted_lead=6. if scheme=='fixed6' else (0. if scheme=='prior' else (
       4.*fade((dose-6.6)/1.8)+4.*fade((dose-8.)/1.0)))
   self.target_index=max(324.,342.-rate*self.predicted_lead)
   self.args['onset']=self.target_index
   if u>=self.target_index:
    self.trigger_record=dict(tick=self.clock,elapsed=self.elapsed6+1,nominal=float(u),dose=float(dose),
       lead=self.predicted_lead,rate=self.rate_index,threshold=self.target_index)
  return super().act(a)
 def diag(self):return [*super().diag(),self.rate_index,self.predicted_lead,self.target_index]
 def report(self):return dict(**super().report(),lead_trigger=self.trigger_record)
def build(w,s,params,arm,scale,cfg):return Early(w,s,params,arm,scale,cfg)
