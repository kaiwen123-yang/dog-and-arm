from runner import *
from recovery_smooth import FIELDS
if __name__=='__main__':
 name=sys.argv[1];width=int(sys.argv[2])
 scenes=read(V/'rec220/scenes.json')
 dest=V/name;dest.mkdir(exist_ok=True);seal(dest/'scenes.json',scenes)
 module=sys.argv[3] if len(sys.argv)>3 else 'recovery_smooth'
 jobs={};batches=[]
 for t in sys.argv[4:]:
  pulse,group=t.split(':');arms=('hold','recover') if group=='pair' else ('recover',)
  block=[]
  for k,sc in scenes.items():
   target=int(pulse.split(',')[int(sc['side']=='push')]) if ',' in pulse else int(pulse)
   for mode in arms:
    key=f'{k}_{target}_{mode}'
    assert key not in jobs
    jobs[key]=dict(controller=mode,mode=mode,module=module,scene=k,load='lo',fault=target or None)
    block.append(key)
  batches.append(block)
 files=sorted(set(['recs.py','recovery_logic.py','recovery_rz.py','recovery_smooth.py',module+'.py']))
 p=plan_for(name,scenes,jobs,files,'No movement of base in recovery. Single +22 mm post-filter x pulse, 0 natural. Hold from rec220 reused for 220. Extra timing is a separate diagnostic. No permission changes for uncertain load, 100 ticks to clear. Fitted prior pose and FK proxies. Compare full E12 after resuming.')
 p['fields']=list(FIELDS);p['hold_ref']=rt.sha(V/'rec220/plan.json')
 p['dependencies']={f:rt.sha(T/'src'/f) for f in ['sup_core.py','handoff_supervisor.py']}
 issue(name,p,batches,width)
