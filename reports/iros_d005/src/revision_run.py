"""Separate pre-authorization and large-angle diagnostics. Frozen forward remains unchanged."""
import sys
from pathlib import Path
import native5_run,native5_resume,flex,yaw_seed
from native5_source import read
class Revision(flex.Flex):
 def configure(self,cfg):
  super().configure(cfg)
  self.reseed={}
  if self.cfg.get('orientation'):
   self.reseed=yaw_seed.apply(self,self.cfg['orientation'])
   assert self.reseed['ok'] and self.reseed['installed']
  self.last_route=None
 def act(self,a):
  delay=self.commanded.get('extra_ticks',0)
  if delay and self.nav.route is not self.last_route:
   gate=self.nav.route
   old=gate.step
   def check(*args,**kw):
    old(*args,**kw)
    if gate.stage and gate.since<51+delay:gate.stage=0
   gate.step=check
   self.last_route=gate
  return super().act(a)
 def report(self):
  return dict(**super().report(),reseed=self.reseed,extra_ticks=self.commanded.get('extra_ticks',0))
def main():
 name=sys.argv[1];d=Path(sys.argv[2]);spec=read(d/'spec.json')
 flex.build=Revision
 native5_run.ctrl5=flex
 if spec.get('prefix_from'):native5_resume.main(name,d)
 else:native5_run.main(name,d)
if __name__=='__main__':main()
