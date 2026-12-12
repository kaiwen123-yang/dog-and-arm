"""Separate high-load exploration: early inward relief and continuous force-dependent rate."""
from revision_run import Revision
from ctrl5 import fade
import native5_run,native5_resume,flex
from native5_source import read
import sys
from pathlib import Path
class Relief(Revision):
 def configure(self,cfg):
  super().configure(cfg)
  self.original_cfg=dict(self.cfg)
  self.peak_demand=0.;self.response=0.;self.throttle=1.
 def act(self,a):
  c=self.nav.obs.cursor;t=c-self.begin4;z=self.original_cfg
  if z and -23<=t<self.begin6-self.begin4:
   # The smooth response acts on the previous filtered onboard force only.
   self.peak_demand=max(self.peak_demand,self.filtered if t>12 else 0.)
   demand=fade((self.peak_demand-.45)/1.1)
   self.response+=.18*(demand-self.response)
   limiting=fade((self.filtered-3.7)/1.3)
   self.throttle+=.12*((1.-z.get('attenuation',.22)*limiting)-self.throttle)
   self.cfg['pace']=z.get('rate',.65)*self.throttle
   self.cfg['center']=z.get('entry',0.)+self.response*z.get('inward',-1.7)*fade((t-2)/34)*fade((z.get('fade_at',130)-t)/52)
   self.cfg['pinch']=z.get('pinch',0.)+self.response*z.get('extra_grip',0.)*fade((t+1)/38)
   self.cfg['dz']=z.get('dz',0.)+self.response*z.get('raise_mm',0.)*fade((t-20)/50)*fade((t*-1+170)/50)
  cmd,e,ok=super().act(a)
  if z and z.get('shorten') and 0<t<self.begin6-self.begin4-32:
   if t+self.offset5>=self.begin6-self.begin4-31-1.e-6:
    self.nav.obs.cursor=self.begin6-31
  return cmd,e,ok
 def report(self):
  return dict(**super().report(),peak_demand=self.peak_demand,throttle=self.throttle)
if __name__=='__main__':
 n,d=sys.argv[1],Path(sys.argv[2]);s=read(d/'spec.json')
 flex.build=Relief;native5_run.ctrl5=flex
 if s.get('prefix_from'):native5_resume.main(n,d)
 else:native5_run.main(n,d)
