"""Pregrasp station trimming. Positive measured forward residual, no truth or source-dependent branches."""
import numpy as np
from load6 import Loaded
from ctrl5 import fade
class Align(Loaded):
 def configure(self,cfg):
  super().configure(cfg)
  self.pre_x=None;self.trim=0.;self.vtrim=0.;self.ztrim=0.;self.ptrim=0.
  self.trim_first=None
 def act(self,a):
  t=self.nav.obs.cursor-self.begin4;cfg=self.settings
  if self.mode6=='axial' and t==-119 and self.est.estimate is not None:
   self.pre_x=float(self.est.estimate[0])
   self.trim=fade((self.pre_x-cfg.get('dead',.00045))/.0021)
  cmd,e,ok=super().act(a)
  start=-118
  end=cfg.get('pre_end',-44)
  signal=self.trim*fade((t-start)/18)*fade((end-t)/18)
  self.vtrim=cfg.get('pre_v',0.)*signal
  self.ztrim=cfg.get('pre_z',0.)*signal
  self.ptrim=cfg.get('pre_pitch',0.)*signal
  if signal and not self.hold:
   if self.trim_first is None:self.trim_first=t
   cmd[0]+=self.vtrim
   self.body_cmd[0]+=self.ztrim;self.body_cmd[1]+=self.ptrim
   self.diagnostic[13]=float(cmd[0]);self.diagnostic[15:17]=self.body_cmd[:2]
  return cmd,e,ok
 def diag(self):return [*super().diag(),self.trim,self.vtrim,self.ztrim,self.ptrim]
 def report(self):return dict(**super().report(),pre_x=self.pre_x,trim=self.trim,first_pre=self.trim_first)
def build(w,s,params,arm,scale,cfg):return Align(w,s,params,arm,scale,cfg)
