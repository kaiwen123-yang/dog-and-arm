"""D006 terminal traction unloading on controller ticks. D is a proxy, not a limit."""
import numpy as np
from effort_proxy import tcp_jacobian
from geo_rz import estimate_base
from ctrl5 import fade,unit
from tx_model import Sense
from shape6 import Shape

class Regulator(Shape):
 def configure(self,cfg):
  super().configure(cfg)
  self.relief_clock=None;self.elapsed6=-1;self.unload=0.;self.effort_frac=None
  self.keep6=np.zeros(3);self.aux_force=np.zeros(3);self.z_sample=None
  self.extra=None
  if cfg.get('axial_observer') and cfg['axial_observer']!=self.method:
   self.extra=Sense(cfg['axial_observer'],seed='mean')
  if not hasattr(self,'late_installed'):
   self.late_installed=True
   prior=self.ik.solve
   def late(p,r,seed,iterations=10):
    if self.unload or np.any(self.keep6):
     _,tan=unit(p)
     p=p-.001*self.unload*tan+self.keep6
    return prior(p,r,seed,iterations=iterations)
   self.ik.solve=late
 def act(self,a):
  t=self.nav.obs.cursor-self.begin4;end=self.begin6-self.begin4
  if self.mode6!='axial':return super().act(a)
  z=self.args; u=t+self.offset5
  if t>=0:self.elapsed6+=1
  if self.extra and -23<=t<end:
   if t==-23:self.extra.prime(*zip(*list(self.history)))
   self.aux_force=self.extra.update(a['p'],a['prev'],self.interp[0])
  # Effective index is used only to start. Once started the counter advances by one per actual control cycle.
  if 0<=t<end and self.relief_clock is None and u>=z.get('onset',end-58):
   self.relief_clock=self.elapsed6
   self.effort_frac=fade((self.filtered-1.2)/1.9)
  if self.relief_clock is not None:
   j=self.elapsed6-self.relief_clock
   envelope=fade((j+1)/z.get('duration',16))*fade((end+57-t)/42)
   self.unload=z.get('relief',0.)*self.effort_frac*envelope
  if z.get('carry',0.) and t>=0 and t<end:
   rot,_=estimate_base(a['p'],self.station,self.yaw,self.est.estimate)
   p=tcp_jacobian(a['p'][16:22])[0]
   self.keep6=z['carry']*(rot@self.alloc.offset(p))
  else:self.keep6.fill(0)
  z['extra_grip']=self.commanded.get('extra_grip',-1.5)-z.get('retain',0.)*self.envelope*(1.-fade((end-31+12-u)/45))
  z['boost']=self.commanded.get('boost',0.)+z.get('fastmiddle',0.)*fade((u-170)/75)
  old=self.integral;prev=self.last_q
  out=super().act(a)
  if self.extra and 0<t<end and prev is not None:
   self.axial=float(self.aux_force@tcp_jacobian(prev)[2][:,-1])
   self.integral=old+.02*(.18781047*self.axial+.07461221*abs(self.axial)*self.axial)
  elif not self.extra:self.aux_force=np.asarray(self.diagnostic[1:4])
  return out
 def diag(self):
  return [*super().diag(),self.unload,*self.keep6,*self.aux_force,self.elapsed6]
 def report(self):
  return dict(**super().report(),unload_start=self.relief_clock,unload_fraction=self.effort_frac,
         axial_observer=self.args.get('axial_observer',self.method))
def build(w,s,params,arm,scale,cfg):return Regulator(w,s,params,arm,scale,cfg)
