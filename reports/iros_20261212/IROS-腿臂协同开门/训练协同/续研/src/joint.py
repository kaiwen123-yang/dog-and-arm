"""Coupled controller check, reuse the newpanel roots but no prior jobs.
reg1 parameters and endpose clear-and-reverify logic are locked before the joint check.
"""
from runner import *
from recovery_rz import Recovery,FIELDS
from endpose import Forecast,ForecastGuard
from regular import Regular
class Coupled(Forecast):
 def __init__(self,w,s,job):
  Recovery.__init__(self,w,s,mode=job['mode'],fault=job['fault'],factory=lambda w,s:Regular(w,s,job))
  self.g=ForecastGuard(self.mode,self.mp,self.nav.obs.nav.coefs,lambda q:self.nav.wrist.pose(q)[0],side=s['side'])
  self.g.direct_clearance=0.
  self.interp_begin=self.interp_end=None
 def report(self):
  return dict(super().report(),regular=self.rz.report())
def build(w,s,job):return Coupled(w,s,job)
if __name__=='__main__':
 name='joint';width=int(sys.argv[1]);base=read(V/'newpanel/plan.json');scenes=base['scenes']
 for key in ('endpose','newpanel'):
  config=read(V/key/'plan.json')
  assert all(rt.sha(V/'src'/p)==v for p,v in config['files'].items())
  assert read(V/key/'state.json')['state']=='complete'
 d=V/name;d.mkdir(exist_ok=True);seal(d/'scenes.json',scenes);jobs={}
 for k,s in scenes.items():
  spec=base['jobs'][k+'_mid_K']
  param=read(V/'endpose/plan.json')
  fault=next(z['fault'] for z in param['jobs'].values() if z['scene']==k and z['fault'] is not None)
  for mode in ('hold','recover'):
   jobs[k+'_'+mode]=dict(spec,controller=mode,module='joint',mode=mode,fault=fault)
 files=['recovery_logic.py','recovery_rz.py','recovery_smooth.py','clear_view.py','endpose.py','tracking.py','arc.py','regular.py','joint.py']
 p=plan_for(name,scenes,jobs,files,'Coupled check on fixed newpanel development roots and medium 1.6Nm resistance. Same GEO + regular RZ before/after a single +22mm station estimate error at reach +245 pull or +300 push. Hold vs observed endpoint recovery. Compare to already completed unperturbed newpanel K on same roots. No reuse as independent confirmation.')
 p['parents']={v:rt.sha(V/v/'plan.json') for v in ['endpose','newpanel']};p['fields']=list(FIELDS)
 p['dependencies']={f:rt.sha(T/'src'/f) for f in ['sup_core.py','handoff_supervisor.py']}
 issue(name,p,[list(jobs)],width)
