"""Independent pull15 appendix. Preserve Refined and only modify the hold approach."""
from ctrl5 import fade,unit
from catch_run import Catch
class Short(Catch):
 def configure(self,cfg):
  super().configure(cfg)
  self.short=cfg
  self.t6=-1;self.start6=None;self.weight6=0.;self.gap6=0.
  if not hasattr(self,'hook6'):
   self.hook6=True;old=self.ik.solve
   def release(p,r,seed,iterations=10):
    if self.gap6:
     _,tan=unit(p)
     p=p-.001*self.gap6*tan
    return old(p,r,seed,iterations=iterations)
   self.ik.solve=release
 def act(self,a):
  t=self.nav.obs.cursor-self.begin4;end=self.begin6-self.begin4;z=self.short
  if t>=0:self.t6+=1
  if z and z.get('mm') and self.start6 is None and 0<=t<end and t+self.offset5>=end-z['remaining']:
   self.start6=self.t6
   self.weight6=fade((self.filtered-1.2)/1.9)
  if self.start6 is not None:
   self.gap6=z['mm']*self.weight6*fade((self.t6-self.start6+1)/z['length'])*fade((end+57-t)/42)
  return super().act(a)
 def diag(self):return [*super().diag(),self.t6,self.gap6,self.weight6]
 def report(self):return dict(**super().report(),onset=self.start6,weight=self.weight6)
def build(w,s,params,arm,scale,cfg):return Short(w,s,params,arm,scale,cfg)
