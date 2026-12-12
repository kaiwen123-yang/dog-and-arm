"""Sequential measured load adjustment. No task-instance labels, no true poses."""
import sys
from pathlib import Path
from high_run import Relief,fade,flex,native5_run,native5_resume,read
import numpy as np
class Adaptive(Relief):
 def configure(self,cfg):
  super().configure(cfg)
  self.sample=[];self.light=0.;self.moderate=0.;self.prev_body=None
  self.release_phase=0;self.measure=[]
 def act(self,a):
  t=self.nav.obs.cursor-self.begin4;z=self.original_cfg
  if z and self.side=='pull':
   if t in (12,44):
    m=float(np.median(self.sample[-(5 if t==12 else 3):]))
    self.measure.append([int(t),m])
    if t==12:self.light=1.-fade((m-.5)/.65)
    else:self.moderate=(1.-self.light)*(1.-fade((m-2.55)/.46))
   u=self.light*fade((t-12)/z.get("ramp_l",24))
   v=self.moderate*fade((t-44)/z.get("ramp_m",9))
   self.cfg['pre']=z.get('pre',0.)+u*z.get('lt',0.)+v*z.get('mt',0.)
   self.cfg['rad']=v*z.get('mr',0.)*fade((195-t)/75)
   self.cfg['lift']=v*z.get('mz',0.)*fade((170-t)/72)
   self.cfg['yaw']=u*z.get('ly',0.)
   z['entry']=u*z.get('lr',0.)
   z['dz']=u*z.get('lz',0.)*fade((178-t)/85)
  cmd,e,valid=super().act(a)
  if -10<=t<47:self.sample.append(self.diagnostic[4])
  if z and z.get('smooth',0):
   # Do not let the nominal clock discontinuity reset the physical posture.
   if self.prev_body is not None:
    step=z['smooth']
    self.body_cmd=np.clip(self.body_cmd,self.prev_body-step,self.prev_body+step).tolist()
    self.diagnostic[15:17]=self.body_cmd
   self.prev_body=np.array(self.body_cmd)
  return cmd,e,valid
 def report(self):return dict(**super().report(),adjust=self.measure,light=self.light,moderate=self.moderate)
if __name__=='__main__':
 n,d=sys.argv[1],Path(sys.argv[2]);s=read(d/'spec.json')
 flex.build=Adaptive;native5_run.ctrl5=flex
 if s.get('prefix_from'):native5_resume.main(n,d)
 else:native5_run.main(n,d)
