"""Prespecified matched second development panel using unchanged D002 endpoints."""
from runner import *
import native2
original_cap=native2.ceiling
def capacity(width):
 running=0
 for name,maximum in [('margin',6),('endpose',5),('grip1',3)]:
  d=V/name;s=read(d/'state.json')
  if s['state']!='complete':running+=min(maximum,len(read(d/'plan.json')['jobs'])-s['done'])
 return min(max(1,13-running),original_cap(width))
if __name__=='__main__':
 native2.ceiling=capacity
 width=int(sys.argv[1]);name='newpanel'
 ref=read(V/'reg1/plan.json');raw=read(V/'load_ref/plan.json')
 assert read(V/'reg1/state.json')['state']=='complete' and read(V/'load_ref/state.json')['state']=='complete'
 for f,h in ref['files'].items():assert rt.sha(V/'src'/f)==h
 scenes=make_scenes(name);jobs={}
 for level in ('hi','mid','lo'):
  for k,s in scenes.items():
   for parent,tag in [(raw,'G'),(ref,'K')]:
    key=k+'_'+level+'_'+tag
    jobs[key]=parent['jobs'][key].copy()
    assert jobs[key]['controller']==tag and jobs[key]['scene']==k and jobs[key]['load']==level
 p=plan_for(name,scenes,jobs,['pair_run.py','regular.py','arc.py','tracking.py'],'Frozen matched second development panel. Four new roots. No changes after reg1. No site intervention. Horizontal TCP bias, bounded nominal-seed solve and timing profile are one compound intervention. Both arms share the same scoring and inputs.')
 p['frozen']={f:rt.sha(V/f/'plan.json') for f in ['load_ref','reg1']}
 issue(name,p,[list(jobs)],width)
