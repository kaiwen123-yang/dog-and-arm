"""Audit sealed D005 tasks and raw artifacts without simulator or training imports."""
from pathlib import Path
import os,sys,json,collections,hashlib
F=Path(os.environ['F']);J=F/'jobs';S=F/'src'
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_bytes())
def audit():
 st=read(F/'status.json')
 waves={p.name:read(p) for p in (F/'plans').glob('*.json')}
 assert sha(S/'decision.json')==st['decision_sha'] and set(waves)==set(st['waves'])
 specs={};wavekeys={}
 for name,plan in waves.items():
  assert sha(F/'plans'/name)==st['waves'][name] and plan['decision']==st['decision_sha']
  for k,h in plan['sources'].items():assert sha(S/k)==h,(name,k)
  for k,spec in plan['tasks'].items():
   assert k not in specs;specs[k]=spec;wavekeys[k]=name
 ledger=[json.loads(x) for p in (F/'logs').glob('20*.jsonl') for x in p.read_text().splitlines()]
 booked=set(st['complete'])
 assert collections.Counter(r['job'] for r in ledger if r['action']=='sealed')==collections.Counter(booked)
 issued={p.parent.name for p in J.glob('*/issued.json')}
 assert collections.Counter(r['job'] for r in ledger if r['action']=='issued')==collections.Counter(issued)
 assert booked<=issued<=set(specs)
 count=collections.Counter();groups=collections.defaultdict(collections.Counter);movies={}
 physical=0;traces=set();ntrace=0;fingerprints=collections.defaultdict(set)
 for k in sorted(booked):
  d=J/k;rec=read(F/'receipts'/(k+'.json'));issue=read(d/'issued.json');r=read(d/'result.json')
  wave=wavekeys[k];group=groups[wave];group['jobs']+=1
  assert rec['job']==issue['job']==k and rec['issued_sha']==sha(d/'issued.json')
  assert rec['result_sha']==sha(d/'result.json')
  assert issue['wave']==wave and issue['wave_sha']==st['waves'][wave]
  assert issue['sources']==waves[wave]['sources'] and issue['decision_sha']==st['decision_sha']
  assert issue['spec_sha']==sha(d/'spec.json') and read(d/'spec.json')==specs[k]
  assert r['physics_steps']==rec['physics_steps'] and r['training_updates']==0
  physical+=r['physics_steps'];group['physics_steps']+=r['physics_steps']
  if 'rows' in r:
   checks=r['rows']
   assert r['meta']==read(d/'native_plan.json') and r['meta']['decision']==st['decision_sha']
   assert r['physics_steps']==r['shared_steps']+sum(v['physics_steps'] for v in checks)
   if r['mode']=='fork':
    prefix=d/'prefix'
    assert r['shared']==read(prefix/'result.json')
    assert sha(prefix/'trace.npz')==r['shared']['trace'] and sha(prefix/'state.pkl.zst')==r['shared']['state']
    if r.get('prefix_from'):
     assert r['shared_steps']==0 and prefix.resolve()==(J/r['prefix_from']/'prefix').resolve()
     count['shared_resume']+=1
    else:
     assert r['shared_steps']==r['shared']['steps'];count['new_prefix']+=1
   assert [v['id'] for v in checks]==[v['id'] for v in specs[k]['candidates']]
   for a in checks:
    dest=d/a['id'];assert a==read(dest/'result.json')
    assert a['trace']==sha(dest/'trace.npz')
    assert a['full']==(a['events']==12 and not a['failure'])
    assert not a['truncated'] and a['physics_steps']==a['steps']-a['origin']
    count[a['mode']]+=1;group['rollouts']+=1;group['E12']+=int(a['full']);group['early']+=int(a['early'])
    ntrace+=1;traces.add(a['trace'])
    if wave in ('10new.json','20transfer.json','24refine.json'):fingerprints[wave].add(a['root'])
  elif 'trace' in r:
   assert sha(d/'trace.npz')==r['trace'];count['no_contact']+=1
  elif r.get('render_only'):
   assert r['sha256']==sha(d/r['file'])
   if r['file']=='movie.mp4':movies[k]=r
   else:count['video_parts']+=1
  else:count['other_checks']+=1
 assert physical==st['physics_steps']
 if '--complete' in sys.argv:
  assert not st['active'] and not st['waiting'] and not st['inspect'] and not st['pending']
  assert issued==booked==set(specs)
  assert len(fingerprints)==3 and all(len(s)==8 for s in fingerprints.values()) and len(set.union(*fingerprints.values()))==24
  assert {'movie05','movie08','highfilm','teamfilm','xfilm','pushfilm'} <= set(movies)
 return dict(time=st['at'],decision_sha=st['decision_sha'],scheduled=len(specs),sealed=len(booked),issued=len(issued),counts=count,
             all_once=True,rollouts=ntrace,unique_trace_files=len(traces),physics_substeps=physical,training_updates=0,
             phases=groups,movies=movies,panel_roots={k:sorted(v) for k,v in fingerprints.items()},
             remaining=sorted(set(specs)-booked),inspect=st['inspect'],audit_physics_steps=0)
if __name__=='__main__':print(json.dumps(audit(),allow_nan=False,sort_keys=True))
