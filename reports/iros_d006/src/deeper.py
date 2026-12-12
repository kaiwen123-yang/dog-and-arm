"""A single pregrasp rule using previous measured base estimate and current kinematics."""
import numpy as np
from regulate6 import Regulator
from effort_proxy import tcp_jacobian
from geo_rz import estimate_base
from ctrl5 import fade

class Depth(Regulator):
 def configure(self,cfg):
  super().configure(cfg)
  self.at_100=None;self.depth6=0.;self.pre0=self.args.get('pre',-.85)
 def act(self,a):
  t=self.nav.obs.cursor-self.begin4;z=self.args
  if t==-100 and self.mode6=='axial':
   R,x=estimate_base(a['p'],self.station,self.yaw,self.est.estimate)
   self.at_100=float(1000*((x+R@tcp_jacobian(a['p'][16:22])[0])[0]-1.405))
   self.depth6=float(np.clip((z.get('target',2.)-self.at_100)*z.get('depth_gain',1.),0.,z.get('max_depth',1.45)))
  if self.mode6=='axial':
   z['pre']=self.pre0-self.depth6
   if t>=12:
    # Light-load command reverses part of the prebias only on a small measured reaction.
    self.original_cfg['lt']=z.get('lt',5.)+z.get('light_advance',0.)+self.depth6*z.get('light_free',0.)
    self.original_cfg['lr']=z.get('lr',3.)+z.get('light_center',0.)
    self.original_cfg['lz']=z.get('lz',4.6)+z.get('light_up',0.)
  return super().act(a)
 def diag(self):return [*super().diag(),self.at_100 if self.at_100 is not None else 0.,self.depth6]
 def report(self):return dict(**super().report(),x100=self.at_100,depth_mm=self.depth6)
def build(w,s,params,arm,scale,cfg):return Depth(w,s,params,arm,scale,cfg)
