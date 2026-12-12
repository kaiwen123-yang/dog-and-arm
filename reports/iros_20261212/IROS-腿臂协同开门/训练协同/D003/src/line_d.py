from stage import *
from joint import Coupled,FIELDS
def build(w,s,job):return Coupled(w,s,job)
if __name__=='__main__':
 scenes=reserve('recovery');jobs={};old=read(V/'joint/plan.json')
 for key,s in scenes.items():
  side=s['side'];ref=old['jobs'][f"dev-{s['draw_index']%4:03}_recover"]
  assert ref['load']=='mid' and ref['fault']==(245 if side=='pull' else 300)
  for condition,pulse in [('original',ref['fault']),('alternate',230 if side=='pull' else 310),('clean',None)]:
   for mode in ('hold','recover'):
    jobs[key+'_'+condition+'_'+mode]=dict(scene=key,load='mid',controller=mode,mode=mode,module='line_d',condition=condition,fault=pulse,pull=ref['pull'],push=ref['push'])
 assert len(jobs)==48
 p=setup('recovery',scenes,jobs,['line_d.py'],'D003 D. Frozen joint.Coupled with no changes. 10Hz camera on both arms through actual termination. One 22 mm body x estimate pulse relative to first permission in phase 2. Clean, original pull 245 push 300, alternate pull 230 push 310, 100 ticks to clear, no base release or loaded retraction.')
 p['fields']=list(FIELDS);p['parent_joint']=rt.sha(V/'joint/plan.json')
 runset(p,[list(jobs)],int(sys.argv[1]))
