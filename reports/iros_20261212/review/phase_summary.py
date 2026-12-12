"""Audit known-development data only. No training or policy selection."""
from pathlib import Path
import json, statistics as S, csv, collections, math, os
D=Path(__file__).resolve().parent
rows=json.loads((D/'phase.json').read_text(encoding='utf-8-sig'))['rows']
pairs=[]
def bounds(y):return [round(min(y),6),round(S.median(y),6),round(max(y),6)]
def s(x,t,j):return x['samples'][str(t)][j]
def summarize(a):
 out={'n':len(a),'roots':len(set(x['root'] for x in a)),'pass':sum(x['full'] for x in a)}
 for t in [35,40,45,50,75,125,200,300]:
  r=[x for x in a if str(t) in x['samples']]
  if not r:continue
  out[t]={'n':len(r),'force100_N':bounds([s(x,t,0) for x in r]),'tangent_mm':bounds([s(x,t,2) for x in r]),'lag_mm':bounds([s(x,t,1) for x in r])}
 return out
p=[x for x in rows if x['task'].startswith('pull')]
dev=[x for x in p if x['panel']!='recovery']
d3=[x for x in p if x['panel']=='recovery']
assert len(dev)==len(d3)==12
stats={load:summarize([x for x in dev if x['load']==load]) for load in ['lo','mid','hi']}
for t in ('pull15','pull25'):
 a=[x for x in dev+d3 if x['load']=='mid' and x['task']==t]
 stats[t]=summarize(a)
 for x in a:
  if 'clean' in x['case']:
   for y in a:
    if x['root']==y['root'] and x!=y:
     pairs.append(dict(root=x['root'],task=t,changed=y['case'],delta_initial_mm=y['initial_signed_mm']-x['initial_signed_mm'],delta_end_s=y['end_s']-x['end_s'],
      **{f'delta_{at}_mm':s(y,at,2)-s(x,at,2) for at in [50,125,200,300]}))
hi=[x for x in dev if x['load']=='hi' and x['events']==4 and x['end_signed_mm']>4.5]
stats['high_failure']=dict(n=len(hi),change_1s_to_2p5s_mm=bounds([s(x,125,2)-s(x,50,2) for x in hi]),seconds_left_at_2p5=bounds([x['end_s']-2.5 for x in hi]))
stats['mid25_recovery_minus_nominal_mm']={k:bounds([r[k] for r in pairs if r['task']=='pull25']) for k in pairs[0] if k.startswith('delta')}
# Known-root descriptive exercise, using sign of effect on E12 only.
base=D.parent/'IROS-腿臂协同开门'/'训练协同'/'续研'/'D002核验.json'
if not base.exists():base=D/'D002.json'
panel=json.loads(base.read_text(encoding='utf8'))['panels']
gk=collections.defaultdict(dict)
for tag in ['load_ref','reg1','newpanel']:
 for x in panel[tag]['rows']:
  root=x['root'];load=x['job']['load']
  gk[root,x['task'],load][x['job']['controller']]=int(x['full'])
assert len(gk)==24 and all(set(y)=={'G','K'} for y in gk.values())
summary=collections.defaultdict(list)
for (root,t,l),v in gk.items():summary[t,root].append(v['K']-v['G'])
stats['paired_by_root']=[dict(task=t,root=r,delta=sum(y)) for (t,r),y in sorted(summary.items())]
stats['paired_by_load']={l:[sum(v[a] for (_,_,j),v in gk.items() if j==l) for a in ['G','K']] for l in ['lo','mid','hi']}
stats['paired_by_task']={t:[sum(v[a] for (_,j,_),v in gk.items() if j==t) for a in ['G','K']] for t in ['pull15','pull25','push15','push25']}
(D/'phase_summary.json').write_text(json.dumps(stats,ensure_ascii=False,indent=2),encoding='utf8')
with (D/'matched_recovery.csv').open('w',newline='',encoding='utf8') as f:
 w=csv.DictWriter(f,fieldnames=list(pairs[0]));w.writeheader();w.writerows(pairs)
for key in stats:
 if key in ['lo','mid','hi','pull15','pull25']:print(key,[(k,stats[key][k]['n'],stats[key][k]['force100_N'],stats[key][k]['tangent_mm']) for k in [40,45,50,125,200,300] if k in stats[key]])
 else:print(key, stats[key] if key!='paired_by_root' else [(y['task'],y['delta'])for y in stats[key]])
