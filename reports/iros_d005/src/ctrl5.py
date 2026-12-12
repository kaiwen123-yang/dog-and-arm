"""D005 controlled motion. Decision inputs are public observations, task and the nominal reference."""
from collections import deque
import numpy as np
from scipy.spatial.transform import Rotation
from domain_variants import Profile
from geo_rz import estimate_base
from effort_proxy import tcp_jacobian
from sense import Sense

def fade(z):
 z=max(0.,min(1.,float(z)))
 return z**3*(10.+z*(-15.+6.*z))
def unit(x):
 v=np.array([x[0]-1.5,x[1]+.425,0.])
 v/=max(1.e-8,np.linalg.norm(v))
 return v,np.array([-v[1],v[0],0.])
class Coordinated(Profile):
 def __init__(self,w,s,params,arm,scale,cfg):
  super().__init__(w,s,params,arm,scale)
  self.task=s['side']+str(s['goal'])
  self.history=deque(maxlen=12)
  self.begin4=int(np.flatnonzero(self.nav.phases==4)[0])
  self.begin6=int(np.flatnonzero(self.nav.phases==6)[0])
  self.original=self.nav.ref.copy();self.nominal=self.ref.copy()
  solve=self.ik.solve
  def adjust(p,r,seed,iterations=10):
   if self.tang or self.rad or self.lift:
    v,t=unit(p)
    p=p+.001*(self.tang*t+self.rad*v+np.array([0.,0.,self.lift]))
   if self.ry:
    r=Rotation.from_rotvec([0.,0.,np.deg2rad(self.ry)]).as_matrix()@r
   return solve(p,r,seed,iterations=iterations)
  self.ik.solve=adjust
  self.configure(cfg)
 def configure(self,cfg):
  self.cfg=cfg.copy() if self.side=='pull' or cfg.get('both_sides') else {}
  self.method=self.cfg.get('sense','none')
  self.force=None
  if self.method in ('body5','body9','analytic'):
   self.force=Sense(self.method,self.cfg.get('seed','mean'))
   if self.history:self.force.prime(*zip(*self.history))
  self.body_cmd=[0.,0.]
  self.filtered=0.;self.gate=0.;self.load_peak=0.;self.offset5=0.;self.tang=self.rad=self.lift=self.ry=0.
  self.firstforce=None;self.firstarm=None;self.firstbody=None;self.max_gate=self.max_advance=0.;self.latched=False
  self.diagnostic=[0.]*18
 def act(self,a):
  cursor=int(self.nav.obs.cursor);t=cursor-self.begin4;end=self.begin6-self.begin4
  p=a['p'];prev=a['prev'];cfg=self.cfg
  self.history.append((p.copy(),prev.copy()))
  f=np.zeros(3);ft=0.;self.tang=self.rad=self.lift=self.ry=0.
  vx=wz=dz=pitch=jaw=0.;self.offset5=0.;self.body_cmd=[0.,0.]
  active=bool(cfg and -104<=t<end+45 and not self.hold)
  if active:
   if self.force and -23<=t<end:
    if t==-23:self.force.prime(*zip(*list(self.history)[:-1]))
    f=self.force.update(p,prev,self.interp[0])
    if f is None:raise ValueError('incomplete force history')
    R,x=estimate_base(p,self.station,self.yaw,self.est.estimate)
    _,tangent=unit(x+R@tcp_jacobian(p[16:22])[0])
    ft=float(-(R@f)@tangent)
   elif self.method=='clock':ft=cfg.get('clock_force',2.2)
   self.filtered+=.33*(ft-self.filtered)
   if t>=cfg.get('detect',18):
    self.load_peak=max(self.load_peak,self.filtered)
    if self.filtered>cfg.get('threshold',1.15) and self.firstforce is None:self.firstforce=t
    val=self.load_peak if cfg.get('latch',True) else self.filtered
    target=fade((val-cfg.get('lower',.65))/cfg.get('span',1.20))
    self.gate+=np.clip(target-self.gate,-.06,.06)
   self.max_gate=max(self.max_gate,float(self.gate))
   g=float(self.gate)
   # Causal retiming: integrate bounded extra progress and rejoin during the original dwell.
   start=cfg.get('accelerate',46);rise=cfg.get('rise',48)
   if t>=0:
    if t==0:self.added=0.
    self.added+=fade((t-start)/rise)*(cfg.get('pace',0.)*g+cfg.get('fixed_rate',0.))
    span=end-31
    at=min(float(span),t+self.added) if t<span else float(t)
    if 10<t<105:at-=cfg.get('soft',0.)*np.sin(np.pi*(t-10)/95.)**2
    self.offset5=at-t
    self.max_advance=max(self.max_advance,float(self.offset5))
    if abs(self.offset5)>1e-9:
     x=at+self.begin4;lo=int(np.floor(x));hi=lo+1;frac=x-lo
     self.nav.ref[cursor,2:8]=(1.-frac)*self.original[lo,2:8]+frac*self.original[hi,2:8]
     self.ref[cursor]=(1.-frac)*self.nominal[lo]+frac*self.nominal[hi]
     self.ref[cursor,3:7]/=np.linalg.norm(self.ref[cursor,3:7])
   pad=fade((t+102)/70)*fade((end+43-t)/41)
   signed=(g if not cfg.get('bidir') else 2*g-1.)
   response=fade((t-20)/54)*fade((end+27-t)/40)*signed
   self.tang=pad*cfg.get('pre',0.)+response*cfg.get('tang',0.)
   self.rad=pad*cfg.get('center',0.)+response*cfg.get('rad',0.)
   self.lift=pad*cfg.get('dz',0.)+response*cfg.get('lift',0.)
   self.ry=pad*cfg.get('yaw',0.)+response*cfg.get('turn',0.)
   jaw=fade((t+9)/23)*fade((end-t)/22)*(cfg.get('pinch',0.)+g*cfg.get('jaw',0.))
   pulse=fade((t-31)/40)*fade((165-t)/44)
   shape=fade((t-31)/55)*fade((min(end-55,235)-t)/55)
   if self.method!='none':
    vx=cfg.get('vx',0.)*g*pulse;wz=cfg.get('wz',0.)*g*pulse
    dz=cfg.get('height',0.)*g*shape;pitch=cfg.get('pitch',0.)*g*shape
   if (vx or wz or dz or pitch) and self.firstbody is None:self.firstbody=t
   if (self.tang or self.rad or jaw or self.ry or self.offset5) and self.firstarm is None:self.firstarm=t
  cmd,e,ok=super().act(a)
  if active and not self.hold:
   if jaw:cmd[8]=np.clip(cmd[8]+jaw/.05*.001,-1.,1.)
   if vx or wz:cmd[:2]=[vx,wz]
   self.body_cmd=[dz,pitch]
  self.diagnostic=[t,*f,ft,self.filtered,self.gate,self.offset5,self.tang,self.rad,self.lift,self.ry,jaw,vx,wz,dz,pitch,float(active)]
  return cmd,e,ok
 def diag(self):return self.diagnostic
 def report(self):
  return dict(**super().report(),sense=self.method,firstforce=self.firstforce,firstbody=self.firstbody,
              firstarm=self.firstarm,max_gate=self.max_gate,max_advance=self.max_advance,load_peak=self.load_peak,
              begin4=self.begin4,begin6=self.begin6)
def build(w,s,params,arm,scale,cfg):return Coordinated(w,s,params,arm,scale,cfg)
