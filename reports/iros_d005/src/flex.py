"""Force-band scheduling and position/load allocation. No sensor labels enter the gate."""
from ctrl5 import Coordinated,fade,np
class Flex(Coordinated):
 def configure(self,cfg):
  super().configure(cfg)
  self.commanded=cfg.copy()
  self.selected=False;self.vals=[];self.pick=None;self.median=None
  self.last_cmd=None
  if not self.cfg:return
  if 'band' in cfg:
   self.cfg=dict(sense=cfg.get('sense','body5'),seed=cfg.get('seed','mean'),detect=9999)
 def act(self,a):
  c=self.nav.obs.cursor;t=c-self.begin4;settings=self.commanded
  # Unmodified prefix. The available rolling window always ends before this tick.
  when=settings.get('when',55)
  if self.cfg and 'band' in settings and t==when:
   assert len(self.vals)>=6
   self.median=float(np.median(self.vals[-6:]))
   lo,hi=settings['band']
   if lo<=self.median<=hi:
    self.pick=t
    self.selected=True
    self.cfg=dict(settings,detect=t,lower=-1.,span=.5,accelerate=t+1)
  cmd,e,ok=super().act(a)
  if self.cfg and -20<=t<90:self.vals.append(self.diagnostic[4])
  return cmd,e,ok
 def report(self):
  return dict(**super().report(),band_trigger=self.pick,band_measurement=self.median)
def build(w,s,params,arm,scale,cfg):return Flex(w,s,params,arm,scale,cfg)
