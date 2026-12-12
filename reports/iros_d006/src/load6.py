"""History-conditioned reorientation and continuous-authority audit."""
from deeper import Depth
from turn6 import apply
from ctrl5 import fade
import numpy as np
class Loaded(Depth):
 def configure(self,cfg):
  self.settings=dict(cfg)
  stripped=dict(cfg)
  self.yaw_active=None;self.timed=None
  if cfg.get('delayed_yaw'):stripped.pop('turn_deg',None)
  super().configure(stripped)
 def act(self,a):
  t=self.nav.obs.cursor-self.begin4
  z=self.settings
  if self.mode6=='axial' and t==48 and z.get('delayed_yaw'):
   # A reference at 120+ cannot influence any prior observation or action.
   self.yaw_active=bool(self.light<.5)
   if self.yaw_active:
    self.wrist6=apply(self,z['turn_deg'],z.get('turn_at',120),z.get('turn_finish',250))
    assert self.wrist6['ok'] and self.wrist6['rate_scaled_bound_under_limit']
  out=super().act(a)
  if self.mode6=='axial' and z.get('scheduled_pose'):
   span=self.begin6-self.begin4
   b=fade((t-31)/55)*fade((min(span-55,235)-t)/55)
   pose=b*np.array([z['height'],z['pitch']])
   if self.timed is None:self.timed=np.zeros(2)
   self.timed+=np.clip(pose-self.timed,-z['smooth'],z['smooth'])
   self.body_cmd=[*self.timed,0.]
   self.diagnostic[15:17]=list(self.timed)
  return out
 def report(self):
  return dict(**super().report(),turn_applied=self.yaw_active,scheduled_pose=bool(self.settings.get('scheduled_pose')))
def build(w,s,params,arm,scale,cfg):return Loaded(w,s,params,arm,scale,cfg)
