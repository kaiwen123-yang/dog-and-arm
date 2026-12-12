"""Separate transfer of the 15-degree schedule onto the 25-degree public motion template."""
from catch_run import Catch
from ctrl5 import fade
from native5_source import F,read
import native5_run,native5_resume
import sys
from pathlib import Path
class LongPull(Catch):
 def configure(self,cfg):
  super().configure(cfg)
  self.first_relief=None;self.back=0.
 def act(self,a):
  t=self.nav.obs.cursor-self.begin4
  z=self.original_cfg
  if z:
   # Single paired activation check because the late window was never reached.
   end=self.begin6-self.begin4-31
   frac=fade((t+self.offset5-(end-210))/66.)
   self.back=frac*z.get('late_mm',0.)*self.response*fade((end+66-t)/38)
   if self.back and self.first_relief is None:self.first_relief=t
   self.original_cfg['pre']=self.base_pre-self.back if hasattr(self,'base_pre') else z['pre']
   if not hasattr(self,'base_pre'):self.base_pre=z['pre']
  return super().act(a)
 def report(self):
  return dict(**super().report(),first_relief=self.first_relief,late_mm=self.original_cfg.get('late_mm',0.))
if __name__=='__main__':
 n,d=sys.argv[1],Path(sys.argv[2])
 native5_run.ctrl5.build=LongPull
 if read(d/'spec.json').get('prefix_from'):native5_resume.main(n,d)
 else:native5_run.main(n,d)
