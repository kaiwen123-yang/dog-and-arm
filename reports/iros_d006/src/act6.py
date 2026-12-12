"""D006 causal force guide with a continuous posture command channel.
Public task, local history and the unmodified RZ/IK. No judge, source or true load input.
"""
import numpy as np
from catch_run import Catch
from flex import Flex
from ctrl5 import fade
from posture_control import Allocator
from tx_model import Sense

class Policy(Catch):
 def configure(self,cfg):
  self.plan6=dict(cfg)
  self.tech=cfg.get('sense','none')
  self.mode6=cfg.get('mode','K')
  self.task6=cfg.get('task',{})
  if self.mode6 in ('ref','route'):
   cfg=self.task6.get(self.task,{}).copy()
   if self.mode6=='route' and cfg:cfg['sense']=self.tech
   self.tech=cfg.get('sense','none')
   self.mode6=cfg.pop('controller','adaptive' if self.task=='pull15' else 'band') if cfg else 'K'
  self.args=dict(cfg)
  if self.mode6=='band':
   super().configure({})
   Flex.configure(self,cfg)
   self.after=10**6
  else:
   super().configure(cfg if self.mode6!='K' else {})
   if self.mode6=='K':self.after=10**6
  if self.tech in ('tx9','tx5') and self.cfg:
   self.force=Sense(self.tech,cfg.get('seed','mean'))
   if self.history:self.force.prime(*zip(*self.history))
  self.alloc=Allocator()
  self.active6=False
  self.level6=0.;self.growth6=0.;self.charge6=0.;self.rate6=0.
  self.high6=None;self.prevforce=0.;self.first_posture=None
  self.command6=np.zeros(3)
  self.timing6=[]
  self.body_cmd=[0.,0.,0.]
 def act(self,a):
  t=self.nav.obs.cursor-self.begin4
  z=self.args
  develop=self.mode6=='long'
  if develop:
   # All feedback here is available strictly before this decision.
   prev=self.filtered
   self.growth6=.8*self.growth6+.2*(prev-self.prevforce)
   self.prevforce=prev
   if 10<=t<360:
    self.charge6+=max(0.,prev)*.02
    self.level6+=.18*(fade((prev-.6)/2.7)-self.level6)
   if t>=39 and self.high6 is None and prev>=3.4:self.high6=t
   progress=t+max(0.,self.offset5)
   self.rate6=fade((t-z.get('ramp_at',60))/z.get('ramp_ticks',42))
   self.original_cfg['rate']=z.get('rate',.75)+z.get('surge',0.)*self.rate6
   self.original_cfg['extra_grip']=z.get('extra_grip',-1.5)-z.get('squeeze',0.)*fade((t-56)/52)*self.level6
   self.original_cfg['pre']=z.get('pre',-.85)-z.get('yield_mm',0.)*fade((progress-z.get('yield_at',270))/70)*self.level6
   self.original_cfg['inward']=z.get('inward',-3.7)+z.get('unbias',0.)*self.growth6
   self.original_cfg['raise_mm']=z.get('raise_mm',2.3)
  if self.mode6 in ('K','band'):cmd,e,v=Flex.act(self,a)
  else:cmd,e,v=super().act(a)
  if develop:
   pc=z.get('posture','active')
   q=fade((t-28)/47)*fade((205-t)/51)
   scale=1. if pc=='fixed' else self.level6
   if pc=='none':scale=0.
   # Reference in meters and radians. Filter in real decision time even on template jumps.
   target=q*scale*np.array([z.get('height',-.0015),z.get('pitch',.0015),z.get('roll',0.)])
   self.command6=target
   self.body_cmd=self.alloc.step(target).tolist()
   if self.first_posture is None and max(map(abs,self.body_cmd))>1.e-9:self.first_posture=t
   self.diagnostic[15:17]=self.body_cmd[:2]
  elif len(self.body_cmd)==2:self.body_cmd=list(self.body_cmd)+[0.]
  self.active6=bool(self.force is not None and -23<=t<self.begin6-self.begin4)
  return cmd,e,v
 def diag(self):
  return [*self.diagnostic,self.body_cmd[2],self.level6,self.growth6,self.charge6,self.rate6,*self.command6,float(self.active6)]
 def report(self):
  return dict(**super().report(),model6=self.tech,route6=self.mode6,high_detect=self.high6,
      dose=self.charge6,first_posture=self.first_posture,limited_posture=self.alloc.limited,clipped_posture=self.alloc.clips)
def build(w,s,params,arm,scale,cfg):return Policy(w,s,params,arm,scale,cfg)
