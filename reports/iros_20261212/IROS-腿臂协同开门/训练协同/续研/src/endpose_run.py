from runner import *
from recovery_smooth import FIELDS
if __name__=='__main__':
 name=sys.argv[1];width=int(sys.argv[2]);src=sys.argv[3]
 if src=='new':scenes=make_scenes(name)
 else:
  scenes=read(V/src/'scenes.json');d=V/name;d.mkdir(exist_ok=True);seal(d/'scenes.json',scenes)
 jobs={};batches=[]
 for pair in sys.argv[4:]:
  block=[]
  for k,s in scenes.items():
   t=int(pair.split(',')[int(s['side']=='push')])
   for mode in ('hold','recover'):
    key=f'{k}_{t}_{mode}';assert key not in jobs
    jobs[key]=dict(controller=mode,mode=mode,module='endpose',scene=k,load='lo',fault=t or None)
    block.append(key)
  batches.append(block)
 files=['endpose_run.py','endpose.py','clear_view.py','recovery_logic.py','recovery_rz.py','recovery_smooth.py']
 p=plan_for(name,scenes,jobs,files,'New development roots. Trigger by +22mm estimator pulse at task-specific reach tick, 0 natural. Fixed matching old hold and margin version. Return to measured pose at least 105mm pull or 101.5mm push at both the historical pose and predicted settled target, require new depth and actual estimated net gain. Original 100-tick withdrawal and 51-tick verification; 0.005m and 6N. No relaxed thresholds.')
 p['fields']=list(FIELDS)
 p['dependencies']={f:rt.sha(T/'src'/f) for f in ['sup_core.py','handoff_supervisor.py']}
 issue(name,p,batches,width)
