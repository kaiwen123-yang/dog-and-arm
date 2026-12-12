"""Read-only end-of-run integrity check. No model stepping, fitting or resubmission."""
from pathlib import Path
import hashlib, json, os, collections, re
from queue_v3 import ready
from domain_shift import EXPECTED,arm_gaps
R=Path(os.environ['R'])
S=R/'src'
J=R/'jobs'
def load(p):return json.loads(p.read_bytes())
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def audit():
 state=load(R/'status.json')
 locks=load(R/'frozen-v3.json')
 assert all(sha(S/k)==v for k,v in locks.items())
 assert state['decision_sha']==locks['decision.json']
 jobs={p.parent.name for p in J.glob('*/issued.json')}
 receipts={p.stem for p in (R/'receipts').glob('*.json')}
 assert receipts==set(state['complete']) and receipts<=jobs
 logs=[json.loads(line) for log in (R/'logs').glob('20*.jsonl') for line in log.read_text().splitlines()]
 assert collections.Counter(r['job'] for r in logs if r['action']=='sealed')==collections.Counter(receipts)
 assert collections.Counter(r['key'] for r in logs if r['action']=='issued')==collections.Counter(jobs)
 done={};files=collections.Counter();ckpts=[]
 for key in sorted(receipts):
  p=J/key
  receipt=load(R/'receipts'/(key+'.json'))
  assert key==receipt['job']
  for a in ('issued','result'):
   assert sha(p/(a+'.json'))==receipt[a+'_sha']
  issue=load(p/'issued.json')
  assert issue['decision']==locks['decision.json'] and issue['job']==key
  for name,h in issue['source'].items():
   if sha(S/name)==h:continue
   # First release predated the inactive push regression check. It was present on disk
   # for 11 pull jobs, but the scorer is imported only by the separate gate task.
   assert re.fullmatch('abc_[0-9]{2}_[ABC]+',key) and name=='abc_gate_run.py',key
   assert h==sha(S/'pre_gate_v1.py')=='c27f434b99f4b6c956a65b2465a9c6dc7f89f7572370659fb1350c703212061f'
   files['pre_gate_unused_v1']+=1
  r=done[key]=load(p/'result.json')
  if r['physics_steps']:
   assert sha(p/'trace.npz')==r['trace']==receipt['trace']
   assert r['steps']==receipt['physics_steps'] and r['events']==len(r['event_log'])
   plan='domain_plan.json' if key.startswith('domain-') else 'abc_plan.json'
   assert sha(p/plan)==r['plan']
   files['traces']+=1
  if r['training_updates']:
   assert r['plan']==sha(p/'force_plan.json') and r['training_updates']==3584
   assert r['reload']['pid']!=r['pid']
   for name,m in r['models'].items():
    proof=r['reload']['verified'][name]
    assert sha(p/(name+'.pt'))==m['sha']==proof['sha']
    assert proof['verified_steps']==m['updates']==512 and proof['exact'] and proof['delta_max']==0
    assert m['initial']!=m['final']
    ckpts.append(m['sha'])
  if key.startswith('force-') and '-eval-' in key:
   assert r['cases']==sha(p/'cases.json') and r['plan']==sha(p/'validation_plan.json')
   assert r['scored_roots']==r['n_roots']==4
   files['evaluations']+=1
  for filename,digest in r.get('evidence',{}).items():
   assert sha(p/filename)==(digest['sha256'] if isinstance(digest,dict) else digest)
   files['diagnostic_files']+=1
 assert state['physics_steps']==sum(r['physics_steps'] for r in done.values())
 assert state['training_updates']==sum(r['training_updates'] for r in done.values())==len(ckpts)*512
 pending=sorted(set(ready(done,jobs))-jobs)
 if state.get('terminal')=='drained':
  assert not pending and jobs==receipts and not state['active'] and not state['inspect']
  assert 'force-comparison-summary' in done and 'shifteval-summary' in done and 'verify-domain' in done
  assert len(ckpts)==84 and not done['abc_gate']['selected']
  assert len([k for k in done if re.fullmatch('abc_[0-9]{2}_[ABC]+',k)])==84
  assert len([k for k in done if k.startswith('abc_fresh_')])==0
  assert all(not r.get('failure') for k,r in done.items() if not r['physics_steps'])
 rows=[r for k,r in done.items() if k.startswith('domain-')]
 groups={}
 for split in ('train','dev','shift_dev'):
  seq=[r for r in rows if r['split']==split]
  groups[split]=dict(roots=len(set(r['root'] for r in seq)),trajectories=len(seq),steps=sum(r['steps'] for r in seq),early=sum(bool((r['entry'] or {}).get('early')) for r in seq))
 assert sum(g['roots'] for g in groups.values())==len(set(r['root'] for r in rows))
 return dict(time=state['at'],terminal=state.get('terminal'),decision_sha=state['decision_sha'],jobs=len(jobs),sealed=len(receipts),
             issued_once=True,unresolved=sorted(jobs-receipts),pending=pending,validated_artifacts=files,
             validated_checkpoints=len(ckpts),sum_verified_steps=len(ckpts)*512,groups=groups,
             sum_physics_steps=state['physics_steps'],active=state['active'],inspect=state['inspect'],
             missing_shift=sorted(set(EXPECTED)-receipts),physics_steps=0,training_updates=0)
if __name__=='__main__':print(json.dumps(audit(),sort_keys=True,allow_nan=False))
