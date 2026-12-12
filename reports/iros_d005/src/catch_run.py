"""Separate D005 IK transition diagnostics, no update to the frozen two panels."""
from steer_run import Adaptive
from team_run import build as team
from native5_source import read
import sys,numpy as np
from pathlib import Path
import native5_run,native5_resume
from collections import deque
class Catch(Adaptive):
 def configure(self,cfg):
  super().configure(cfg)
  self.transitions=[];self.longest=0;self.stale=0;self.track=False;self.catch_count=0
  self.latent=None;self.gate_xy=None;self.selected_route='normal'
  self.slope=cfg.get('slope',.0015);self.after=cfg.get('after',25)
  if not hasattr(self,'original_solver'):
   self.original_solver=self.ik.solve
   self.odometry=deque(maxlen=25)
   def update(p,r,seed,iterations=10):
    q,pe,ae=self.original_solver(p,r,seed,iterations=iterations)
    if pe>=.002 or ae>=.03:
     self.stale+=1;self.longest=max(self.longest,self.stale)
     return q,pe,ae
    if self.stale:
     self.transitions.append((self.clock-1,self.stale,float(np.max(abs((q-seed)-self.offset)))))
     if self.stale>=self.after:self.track=True
     self.stale=0
    if self.track:
     # Limit only the change in the IK correction on re-entry. The nominal
     # target and the servo interpolation below the controller are unchanged.
     delta=(q-seed)-self.offset
     amp=float(np.max(np.abs(delta)))
     if amp<=self.slope:self.track=False
     else:
      self.catch_count+=1
      q=np.clip(seed+self.offset+delta*(self.slope/amp),self.ik.bounds[:,0],self.ik.bounds[:,1])
    return q,pe,ae
   self.ik.solve=update
 def act(self,a):
  e=self.est.estimate
  if e is not None and self.engage is not None:self.odometry.append(float(np.linalg.norm(e[:2])))
  if self.latent is not None and self.nav.obs.cursor>=self.begin4-121:
   assert len(self.odometry)==25
   estimate=float(np.median(self.odometry))
   c=self.latent
   if estimate<=c['max_xy']:
    self.configure(c);self.selected_route='team'
   else:
    self.latent=None;self.selected_route='K'
   self.gate_xy=estimate
  return super().act(a)
 def report(self):
  return dict(**super().report(),transitions=self.transitions,longest=self.longest,
              catch_count=self.catch_count,admission_xy=self.gate_xy,route=self.selected_route)
def build(w,s,params,arm,scale,cfg):
 if not cfg or s['side']!='pull' or s['goal']!=15:return team(w,s,params,arm,scale,cfg)
 c=cfg['pull15']
 a=Catch(w,s,params,arm,scale,{} if c.get('max_xy') else c)
 if c.get('max_xy'):a.latent=c
 return a
if __name__=='__main__':
 n,d=sys.argv[1],Path(sys.argv[2]);s=read(d/'spec.json')
 native5_run.ctrl5.build=build
 if s.get('prefix_from'):native5_resume.main(n,d)
 else:native5_run.main(n,d)
