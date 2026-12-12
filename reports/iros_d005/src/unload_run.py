"""D005 late relief. Reference phase is from the actor, never actual door angle."""
import sys
from pathlib import Path
from high_run import Relief,fade,flex,native5_run,native5_resume,read
class Unload(Relief):
 def act(self,a):
  t=self.nav.obs.cursor-self.begin4;z=self.original_cfg
  if z:
   prog=t+self.offset5
   scale=fade((prog-z.get('unload_begin',185))/z.get('unload_interval',75))
   self.cfg['pre']=z.get('pre',0.)-z['backoff']*scale*fade((self.begin6-self.begin4+43-t)/35)*self.response
   # Begin posture recovery before adaptive motion rejoins the final nominal dwell.
   posture=fade((270-prog)/70)
   for k in ('height','pitch'):self.cfg[k]=z.get(k,0.)*posture
  return super().act(a)
if __name__=='__main__':
 n,d=sys.argv[1],Path(sys.argv[2]);s=read(d/'spec.json')
 flex.build=Unload;native5_run.ctrl5=flex
 if s.get('prefix_from'):native5_resume.main(n,d)
 else:native5_run.main(n,d)
