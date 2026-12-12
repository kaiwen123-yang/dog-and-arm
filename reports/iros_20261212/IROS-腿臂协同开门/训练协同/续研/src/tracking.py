"""Body-relative axial preload of the nominal wrist trajectory, no change of base or scoring."""
from runner import *
class Tracking(RZ):
 def __init__(self,w,s,job):
  super().__init__(w,s)
  self.job=job;self.side=s['side'];q=self.nav.phases
  self.begin=int(np.flatnonzero(q==3)[0])-70;self.end=int(np.flatnonzero(q==7)[0])
  self.mag=float(job['offset_mm'])*.001
  self.applied_delta=np.zeros(3);self.ramp=0.
  solve=self.ik.solve
  def command(p,r,seed,iterations=10):
   # Horizontal tool approach projected perpendicular to finger closure.
   unit=np.array([r[1,1],-r[0,1],0.]);unit/=max(np.linalg.norm(unit),1e-8)
   if self.side=='push':unit=-unit
   self.applied_delta=self.mag*self.ramp*unit
   return solve(p+self.applied_delta,r,seed,iterations=iterations)
  self.ik.solve=command
 def act(self,a):
  c=self.nav.obs.cursor
  ramp=max(0.,min(1.,(c-self.begin)/50.,(self.end+55-c)/55.))
  self.ramp=ramp*ramp*(3-2*ramp);self.applied_delta=np.zeros(3)
  return super().act(a)
 def diag(self):return [self.ramp,*self.applied_delta]
 def report(self):return dict(arm_offset_mm=self.job['offset_mm'],begin_ref=self.begin,fade_at=self.end)
def build(w,s,job):return Tracking(w,s,job)
def pair(name,mod,tag,extra,notes,width=8,src='load_ref',files=()):
 ref=V/src
 assert read(ref/'state.json')['state']=='complete'
 base=read(ref/'plan.json');scenes=base['scenes'];dest=V/name;dest.mkdir(exist_ok=True);seal(dest/'scenes.json',scenes)
 jobs={k.rsplit('_',1)[0]+'_'+tag:dict(scene=r['scene'],load=r['load'],controller=tag,module=mod,**extra) for k,r in base['jobs'].items()}
 pp=plan_for(name,scenes,jobs,sorted(set([mod+'.py','tracking.py',*files])),notes)
 pp.update(reference=rt.sha(ref/'plan.json'),reference_run=src)
 issue(name,pp,run_batches(jobs),width)
def run_batches(jobs):return [[k for lev in ['mid','hi','lo'] for k in jobs if jobs[k]['load']==lev]]
if __name__=='__main__':
 pair('bias1','tracking','B',dict(offset_mm=2.6),'Paired with G, 2.6mm horizontal wrist pre-position along pad. Same base, template clock, jaw and release. No privileged control.')
