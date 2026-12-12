"""Audit sealed D004 2 x 2 report inputs. No work submitted. Reweight by trajectory then physical root.
Read under current D004 run. Use --partial for admission / completeness check.
"""
import sys,json,hashlib,collections,itertools,statistics,math
from pathlib import Path
R=Path('/root/autodl-tmp/iros-d004-20261212')
J=R/'jobs'
modes=('reference','motion','environment','mixed')
models=('analytic','clock','body1','body5','body9','body17','arm9','direct9')
seeds=(4101,4102,4103)
partial='--partial' in sys.argv
def obj(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def sealed(key):
 f=R/'receipts'/(key+'.json')
 if not f.exists():return None
 z=obj(f);p=J/key
 assert sha(p/'result.json')==z['result_sha'] and sha(p/'issued.json')==z['issued_sha']
 row=obj(p/'result.json')
 assert row['key']==key and not row.get('failure'),(key,row.get('failure'))
 return row
def avg(x):return statistics.mean(x) if x else None
def groups(cases,model,region):
 data=collections.defaultdict(list)
 for t in cases:
  y=t['metrics'][region][model]
  if y['n']:data[t['root']].append(y)
 count=sum(len(z)for z in data.values())
 n=sum(v['n']for rows in data.values()for v in rows)
 if not n:return dict(n=0,roots=0,trajectories=0)
 eq={k:avg([v['vector_mean_N']for v in rows])for k,rows in data.items()}
 return dict(n=n,trajectories=count,roots=len(data),root_equal_N=avg(list(eq.values())),per_root_N=eq,
      pooled_N=sum(v['vector_mean_N']*v['n']for rows in data.values()for v in rows)/n,
      flagged=sum(v['over05']for rows in data.values()for v in rows))
def run():
 tr_roots=valid=None;out={};points=[];errors={};missing=[];train_counts={};learned=0
 for p,seed in itertools.product(modes,seeds):
  name='nominal' if p=='reference' else p
  key=f'force-{name}-train-{seed}';t=sealed(key)
  if not t:missing.append(key);continue
  plan=J/key/'force_plan.json'
  assert sha(plan)==t['plan']
  q=obj(plan);roots={r['root']for r in q['parents']}
  assert q['seed']==seed and q['budget']==512 and q['batch']==128
  if not tr_roots:tr_roots=roots
  assert len(roots)==4 and roots==tr_roots
  assert len(q['parents'])==dict(reference=4,motion=12,environment=12,mixed=36)[p]
  train_counts[p]=len(q['parents'])
  assert len(t['models'])==7
  for m,w in t['models'].items():
   v=t['reload']['verified'][m]
   assert v['exact'] and v['delta_max']==0 and v['writer']!=t['reload']['pid'] and v['verified_steps']==512
   assert v['sha']==sha(J/key/(m+'.pt'))==w['sha'] and w['final']!=w['initial']
   learned+=v['verified_steps'];points.append([p,seed,m,v['sha']])
  k=f'force-{p}-eval-{seed}';z=sealed(k)
  if not z:missing.append(k);continue
  e=J/k; assert z['cases']==sha(e/'cases.json') and z['plan']==sha(e/'validation_plan.json')
  u=obj(e/'validation_plan.json')
  assert u['train_plan']==t['plan'] and u['weights']=={m:v['sha'] for m,v in t['models'].items()}
  if valid is None:valid=u['valid']
  assert valid==u['valid'] and len(valid)==36 and len({r['root']for r in valid})==4
  assert not tr_roots&{r['root']for r in valid}
  cases=obj(e/'cases.json')['traces']
  assert [r['trace']for r in cases]==[r['trace']for r in valid]
  rec={}
  for m in models:
   row={seg:groups(cases,m,seg)for seg in ('moving','stopped','loaded','all')}
   delays=[x['onset'][m]for x in cases if x['onset'][m]['eligible']]
   row['timing']=dict(eligible=len(delays),missed=sum(v['missed']for v in delays),
       late=sum(v.get('delay_ms',0)>0 for v in delays),late_100=sum(v.get('delay_ms',0)>=100 for v in delays),
       pretrigger=sum(v['pretrigger']for v in delays))
   for tag in ('moving','stopped','loaded','all'):
    assert abs(row[tag]['pooled_N']-z['by_window'][tag][m]['vector_mean_N'])<1e-6
   for side in ('pull','push'):
    for band in ('low','mid','high'):
     subset=[x for x in cases if x['task'].startswith(side) and x['variant'].startswith('mix_'+band+'_')]
     assert len(subset)==6
     row[side+'_'+band]=groups(subset,m,'loaded')
   rec[m]=row
  out.setdefault(p,{})[seed]=rec
 if missing and not partial:raise RuntimeError(missing)
 summary={};interaction={}
 if not missing:
  assert learned==43008 and len(points)==84
  for model in models:
   summary[model]={}
   for key in ('moving','stopped','loaded','all','pull_low','pull_mid','pull_high','push_low','push_mid','push_high'):
    cell={p:[out[p][s][model][key]['root_equal_N'] for s in seeds]for p in modes}
    values={p:avg(cell[p]) for p in modes}
    a,b,c,d=(values[p]for p in modes)
    summary[model][key]=dict(mean=values,matched_seed=cell,mixed_minus_reference=d-a,
      motion_effect=.5*((b-a)+(d-c)),environment_effect=.5*((c-a)+(d-b)),interaction=d-b-c+a)
   interaction[model]=dict()
   for p in modes:
    z=[out[p][s][model]['timing']for s in seeds]
    interaction[model][p]=z
 print(json.dumps(dict(training_updates=learned,verified_models=len(points),checkpoints=points,
       train_counts=train_counts,training_roots=sorted(tr_roots or []),pending=missing,summary=summary,
       timing=interaction,by_seed=out,units='root-equal after per-trajectory means. Lower is better. Negative effect is an improvement. 4 validation roots, 9 trajectories per root.'),allow_nan=False))
if __name__=='__main__':run()
