"""Pull-only diagnostic. Same RZ roll-out, change just the jaw target during template grip and opening."""
from regular import *
class Clamp(Regular):
 def __init__(self,w,s,job):
  super().__init__(w,s,job)
  self.first=int(np.flatnonzero(self.nav.phases==4)[0])
  self.release=int(np.flatnonzero(self.nav.phases==6)[0])
  self.bias=0.
 def act(self,a):
  c=self.nav.obs.cursor
  u,e,ok=super().act(a)
  t=np.clip(min((c-self.first+7)/30.,(self.release-c)/22.),0.,1.)
  self.bias=float((self.job['closure_mm']*.001-.010)*t*t*(3-2*t))
  if self.bias!=0 and not self.hold:
   u[8]=np.clip(u[8]+self.bias/.05,-1.,1.)
  return u,e,ok
 def diag(self):return [*super().diag(),self.bias]
def build(w,s,job):return Clamp(w,s,job)
def launch(name,tag,module,params,notes,width=6,files=()):
 base=read(V/'load_ref/plan.json');scenes=base['scenes'];d=V/name;d.mkdir(exist_ok=True);seal(d/'scenes.json',scenes)
 jobs={k.rsplit('_',1)[0]+'_'+tag:dict(scene=r['scene'],load=r['load'],controller=tag,module=module,**params) for k,r in base['jobs'].items() if scenes[r['scene']]['side']=='pull'}
 pp=plan_for(name,scenes,jobs,sorted(set(['regular.py','clamp.py','arc.py','tracking.py',module+'.py',*files])),notes)
 pp.update(reference=rt.sha(V/'load_ref/plan.json'),reference_run='load_ref',secondary_ref=rt.sha(V/'reg1/plan.json'))
 issue(name,pp,run_batches(jobs),width)
if __name__=='__main__':
 launch('grip1','C','clamp',dict(pull=[3.35,5.9,2.35],closure_mm=5.),'Only pull, reusing all reg1 push receipts. Smooth additional 5mm jaw setpoint on template, not measured width. No physical motor limit, safety cutoff or fixture change.',width=3)
