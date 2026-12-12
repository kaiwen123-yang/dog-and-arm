"""D004 continuation. Never infer a successful parent from file existence alone."""
from queue_plan import initial,ready as original,tasks
from force_panels import PANELS,parent_names
from itertools import zip_longest
def qualify(done):
 start=initial()
 assert len({done[k]['root'] for k in start})==8
 assert len({done[k]['partition'] for k in start})==1
 assert all(done[k]['hidden_invariance']==done[k]['decisions'] for k in start)
 prefix='domain-train-pull25-00-'
 return all(done[prefix+x]['factor_verified'] for x in ('friction','damping')) and all(done[prefix+x]['arm_verified'] for x in ('low_carry','high_carry'))
def extra(done):
 # Admission requires both arms, measured carry height, joint path, both physical factors.
 pilot=['domain-train-pull25-00-'+x for x in ['friction','damping','low_carry','high_carry']]
 if not all(k in done for k in pilot) or not qualify(done):return
 for panel in PANELS:
  tr='nominal' if panel=='reference' else panel
  if panel!='reference' and not all(k in done for k in parent_names(tr,'train')):continue
  ready=all(k in done for k in parent_names('mixed','dev'))
  for seed in (4101,4102,4103):
   train=f'force-{tr}-train-{seed}'
   yield train
   if ready and train in done:yield f'force-{panel}-eval-{seed}'
  if all(f'force-{panel}-eval-{seed}' in done for seed in (4101,4102,4103)):yield f'force-{panel}-summary'
 if all(f'force-{p}-summary' in done for p in PANELS):yield 'force-comparison-summary'
 for k in parent_names('motion','train'):yield k
 for k in parent_names('environment','train'):yield k
 for k in parent_names('environment','train'):yield k.replace('domain-train-', 'domain-dev-')
 for a,b in zip(parent_names('mixed','train'),parent_names('mixed','dev')):
  for k in (a,b):
   head,kind=k.split('_',2)[0:2]
   if head+'_'+kind+'_reference' in done:yield k
 for variant in ('wrist_lead','elbow_first','outboard_pregrasp','inboard_pregrasp'):
  yield 'domain-train-pull25-00-'+variant
def ready(done,issued):
 a,b=[],[]
 for k in original(done,issued):
  if k.startswith('abc_') and k not in issued:a.append(k)
  else:yield k
 for k in extra(done):
  if k.startswith('force-'):yield k
  elif k not in issued:b.append(k)
 for pair in zip_longest(a,b):
  for k in pair:
   if k is not None:yield k
