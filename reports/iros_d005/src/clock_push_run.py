"""Explicit clock-only correction for the post hoc push probe.
The first flex wrapper did not propagate a non-default constant on the pre-gate ticks.
"""
import sys
from pathlib import Path
import native5_run,native5_resume,flex
from native5_source import read
class Constant(flex.Flex):
 def configure(self,cfg):
  super().configure(cfg)
  if cfg.get('sense')=='clock':
   self.cfg['clock_force']=float(cfg['clock_force'])
 def report(self):
  out=super().report()
  if self.method=='clock' and self.median is not None: assert self.median==self.commanded['clock_force']
  return out
if __name__=='__main__':
 n,d=sys.argv[1],Path(sys.argv[2]);spec=read(d/'spec.json')
 flex.build=Constant;native5_run.ctrl5=flex
 if spec.get('prefix_from'):native5_resume.main(n,d)
 else:native5_run.main(n,d)
