"""D006 axial estimate. Contributions use only a completed observation interval.
Calibration on the 12 historical development trajectories is external to this actor.
"""
import numpy as np
from ctrl5 import fade,unit
from act6 import Policy
from catch_run import Catch
from effort_proxy import tcp_jacobian
from posture_control import Allocator

class Shape(Policy):
 def configure(self,cfg):
  super().configure(cfg)
  self.integral=0.;self.axial=0.;self.budget=0.;self.envelope=0.;self.lag_gate=0.
  self.activation=None;self.terminal_approach=None
  self.peak_acc=0.;self.last_q=None
  self.shift6=np.zeros(3)
  self.wrist6=None
  if not hasattr(self,'shift_installed'):
   self.shift_installed=True
   original=self.ik.solve
   def adjusted(p,r,seed,iterations=10):
    if np.any(self.shift6):
     rad,tan=unit(p)
     p=p+.001*(self.shift6[0]*tan+self.shift6[1]*rad+np.array([0.,0.,self.shift6[2]]))
    return original(p,r,seed,iterations=iterations)
   self.ik.solve=adjusted
  if cfg.get('turn_deg'):
   from turn6 import apply
   self.wrist6=apply(self,cfg['turn_deg'],cfg.get('turn_at',120),cfg.get('turn_finish',250))
   assert self.wrist6['ok']
  self.profile=cfg.get('drift','measured')
  if self.mode6=='axial':
   self.last_q=self.history[-1][0][16:22].copy() if self.history else None
 def act(self,a):
  if self.mode6!='axial':
   return super().act(a)
  j=self.nav.obs.cursor;t=j-self.begin4
  z=self.args
  u=t+self.offset5;finish=self.begin6-self.begin4-31
  # Previous completed update drives a smooth speed/attitude adjustment.
  d=self.integral if self.profile=='measured' else (max(0.,t-42)*.054 if self.profile=='time' else 0.)
  self.budget=d
  k=fade((d-z.get('d0',1.45))/z.get('ds',3.4))*fade((t-z.get('start',91))/z.get('window',36))
  if k>0 and self.activation is None:self.activation=t
  self.envelope=k
  self.original_cfg['rate']=z.get('rate',.75)+z.get('boost',0.)*k
  self.original_cfg['extra_grip']=z.get('extra_grip',-1.5)-z.get('firm',0.)*k*fade((finish+12-u)/45)
  self.original_cfg['pre']=z.get('pre',-.85)-k*z.get('back',0.)*fade((u-z.get('ease',270))/72)
  self.original_cfg['inward']=z.get('inward',-3.7)
  # Explicit optional center correction through the measured arm target.
  self.shift6=np.array([z.get('tangent',0.),z.get('radial',0.),z.get('up',0.)])*k*fade((finish+5-u)/z.get('returning',68))
  self.original_cfg['fade_at']=z.get('fade_at',172)
  if z.get('gentle') and k>0:
   self.original_cfg['rate']-=min(.50,z['gentle'])*k*fade((u-220)/72)
  if u>=finish-100 and self.terminal_approach is None:self.terminal_approach=t
  cmd,e,valid=Catch.act(self,a)
  if 0<t<self.begin6-self.begin4 and self.last_q is not None:
   self.axial=float(self.diagnostic[1:4]@tcp_jacobian(self.last_q)[2][:,-1])
   self.integral+=.02*(.18781047*self.axial+.07461221*abs(self.axial)*self.axial)
  self.last_q=a['p'][16:22].copy()
  if t>=0 and t<self.begin6-self.begin4:
   self.peak_acc=max(self.peak_acc,self.integral)
  pc=z.get('posture','active')
  if pc=='none':self.body_cmd=[0.,0.,0.]
  else:
   old=np.r_[self.body_cmd,0.]
   factor=k if pc=='active' else fade((t-76)/42)
   target=factor*fade((u-92)/62)*fade((finish-u)/70)*np.array([z.get('new_z',0.),z.get('new_pitch',0.),z.get('new_roll',0.)])
   if pc=='none':target*=0.
   self.command6=target.copy()
   correction=self.alloc.step(target)
   # Retain the exact previously qualified pitch-height startup.
   self.body_cmd=np.clip(old+correction,[-.003,-.005,-.003],[.003,.005,.003]).tolist()
   if max(map(abs,self.body_cmd))>1e-10 and self.first_posture is None:self.first_posture=t
  self.diagnostic[15:17]=self.body_cmd[:2]
  self.active6=bool(self.force is not None and -23<=t<self.begin6-self.begin4)
  return cmd,e,valid
 def diag(self):
  return [*super().diag(),self.axial,self.integral,self.budget,self.envelope,*self.shift6]
 def report(self):
  return dict(**super().report(),dose_mm=self.integral,peak_mm=self.peak_acc,dose_rule=self.profile,
              response_tick=self.activation,terminal_approach=self.terminal_approach,wrist6=self.wrist6)

def build(w,s,params,arm,scale,cfg):
 return Shape(w,s,params,arm,scale,cfg)
