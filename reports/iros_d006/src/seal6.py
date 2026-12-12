"""D006 final accounting. Authenticate receipts, dispatch, diagnostics, arrays and weights."""
import json,os,sys,hashlib,collections
from pathlib import Path
G=Path(os.environ['G']);F=Path(os.environ['F']);S=G/'src';J=G/'jobs'
def read(p):return json.loads(p.read_bytes())
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def audit():
 status=read(G/'status.json');dec=read(S/'decision.json')
 assert dec['previous_sha256']==sha(F/'src/decision.json')
 assert status['decision_sha']==sha(S/'decision.json') and not status['inspect']
 specs={};waves={}
 for p in sorted((G/'plans').glob('*.json')):
  c=read(p);assert status['waves'][p.name]==sha(p) and c['decision']==status['decision_sha']
  for k,h in c['sources'].items():assert sha(S/k)==h,k
  for k,s in c['tasks'].items():
   assert k not in specs;specs[k]=s;waves[k]=p.name
 logs=[json.loads(x) for p in (G/'logs').glob('20*.jsonl') for x in p.read_text().splitlines()]
 issued={p.parent.name for p in J.glob('*/issued.json')}
 receipts={p.stem for p in (G/'receipts').glob('*.json')}
 assert receipts==set(status['complete']) and receipts<=issued<=set(specs)
 for action,values in (('issued',issued),('sealed',receipts)):
  assert collections.Counter(v['job'] for v in logs if v['action']==action)==collections.Counter(values)
 cnt=collections.Counter();groups=collections.defaultdict(collections.Counter);traces=set();models={};movies={}
 roots=collections.defaultdict(set)
 for k in sorted(receipts):
  d=J/k;wave=waves[k];g=groups[wave];g['tasks']+=1
  rec=read(G/'receipts'/(k+'.json'));r=read(d/'result.json');i=read(d/'issued.json')
  assert rec['job']==i['job']==k and sha(d/'result.json')==rec['result_sha'] and sha(d/'issued.json')==rec['issued_sha']
  assert read(d/'spec.json')==specs[k] and sha(d/'spec.json')==i['spec_sha']
  assert wave==i['wave'] and i['wave_sha']==status['waves'][wave] and i['decision_sha']==status['decision_sha']
  assert i['sources']==read(G/'plans'/wave)['sources']
  for a in ('physics_steps','training_updates'):
   assert r[a]==rec[a];g[a]+=r[a];cnt[a]+=r[a]
  if 'rows' in r:
   assert read(d/'native_plan.json')==r['meta'] and r['meta']['decision']==status['decision_sha']
   assert r['physics_steps']==r['shared_steps']+sum(u['physics_steps'] for u in r['rows'])
   assert r['spec_sha']==i['spec_sha']
   if wave in ('20panel.json','22domain.json','27shortnew.json','29timingnew.json'):
    roots[wave].add(r['meta']['root'])
   if r['mode']=='fork':
    q=Path(r['prefix_origin']).resolve()
    assert q.parent.parent in (J,F/'jobs') and read(q/'result.json')==r['shared']
    assert sha(q/'trace.npz')==r['shared']['trace'] and sha(q/'state.pkl.zst')==r['shared']['state']
    cnt['prefixes_created' if r['shared_steps'] else 'prefixes_reused']+=1
   assert len(r['rows'])==len(specs[k]['candidates'])
   for v,x in zip(r['rows'],specs[k]['candidates']):
    assert v['id']==x['id'] and dict(v['cfg'],id=v['id'])==x and not v['truncated']
    assert read(d/v['id']/'result.json')==v and sha(d/v['id']/'trace.npz')==v['trace']
    assert v['physics_steps']==v['steps']-v['origin']
    assert v['full']==(v['events']==12 and not v['failure']) and v['clean_full']==(v['full'] and not v['early'])
    cnt[r['mode']]+=1;g[r['mode']]+=1;g['E12']+=int(v['full']);g['clean_E12']+=int(v['clean_full']);g['early']+=int(v['early'])
    traces.add(v['trace'])
  elif r['training_updates']:
   assert r['reload']['pid']!=r['pid'] and r['plan']==sha(d/'tx_plan.json')
   assert r['training_updates']==1024
   for name,m in r['models'].items():
    check=r['reload']['verified'][name]
    assert m['sha']==check['sha']==sha(d/(name+'.pt')) and m['initial']!=m['final']
    assert check['verified_steps']==m['updates']==512 and check['exact'] and check['max_anchor_delta']==0 and check['max_mask_error']<1e-6
    models[k+'_'+name]=m['sha']
  elif k.startswith('tx-'):
   assert r['plan']==sha(d/'validation_plan.json') and r['qualified']
   for a,h in r['files'].items():assert h==sha(d/(a+'.json'))
   cnt['offline_evaluations']+=1
  elif 'trace' in r:
   assert r['trace']==sha(d/'trace.npz');cnt['unloaded']+=1
  elif r.get('render_only'):
   assert sha(d/r['file'])==r['sha256']
   if r['file']=='movie.mp4':
    movies[k]=dict(sha=r['sha256'],frames=r['frames'],pair=r['metadata']['pair'],duration_s=r['metadata']['duration_s'])
   else:cnt['segments']+=1
  else:cnt['other_checks']+=1
 assert cnt['training_updates']==status['training_updates'] and cnt['physics_steps']==status['physics_steps']
 assert len(set.union(*roots.values()))==sum(len(z) for z in roots.values())
 if '--complete' in sys.argv:
  assert not status['active'] and not status['pending'] and not status['waiting']
  assert set(specs)==receipts==issued and len(movies)==7 and len(models)==6 and len(roots)==4
 return dict(checked_at=status['at'],issued=len(issued),sealed=len(receipts),planned=len(specs),outstanding=sorted(set(specs)-receipts),counts=cnt,all_issued_once=True,unique_trace_files=len(traces),groups=groups,
  verified_models=models,verified_videos=movies,disjoint_fresh_roots={k:sorted(x) for k,x in roots.items()},decision=status['decision_sha'],integrity_check_physics=0)
if __name__=='__main__':print(json.dumps(audit(),allow_nan=False,sort_keys=True))
