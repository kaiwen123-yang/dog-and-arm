"""From this report directory: python -B summarize.py. Pure standard library except NumPy. No SSH required."""
from pathlib import Path
import json,csv,math,hashlib,collections as C,statistics as st,sys
import numpy as np
D=Path(__file__).resolve().parent
def save(name,x):
 (D/name).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
def export(name,x):
 with (D/name).open('w',encoding='utf-8-sig',newline='')as fp:
  w=csv.DictWriter(fp,fieldnames=list(dict.fromkeys(k for v in x for k in v)))
  w.writeheader();w.writerows(x)
def read(k):return json.loads((D/k).read_text(encoding='utf-8-sig'))
def med(seq):
 s=list(seq);return round(float(st.median(s)),6) if s else None
def group(v,k):return {q['i']:q for q in v if q['variant']==k}
def exact(win,loss):
 n=win+loss
 return min(1.,sum(math.comb(n,i)for i in range(min(win,loss)+1))*2/2**n)
def wilson(k,n):
 z=1.959963984540054;p=k/n
 return [round(100*(p+z*z/(2*n)+s*z*math.sqrt((p*(1-p)+z*z/(4*n))/n))/(1+z*z/n),4)for s in [-1,1]]
tasks=['pull15','pull25','push15','push25']
def paired(pool,a,b):
 # A minus B. Pair bootstrap resamples whole scenes within task. No resampling over control ticks.
 left,right=group(pool,a),group(pool,b)
 keys=sorted(set(left)&set(right))
 for i in keys:assert left[i]['scene']==right[i]['scene']
 z={t:np.array([int(left[i]['full'])-int(right[i]['full'])for i in keys if left[i]['task']==t])for t in tasks}
 aa=np.concatenate(list(z.values()));n=len(keys);wins=int(sum(aa>0));losses=int(sum(aa<0))
 rng=np.random.default_rng(20261212)
 dist=sum(arr[rng.integers(0,len(arr),(30000,len(arr)))].sum(1) for arr in z.values() if len(arr))*100/n
 return dict(A=a,B=b,n=n,rescues=wins,regressions=losses,delta_pp=100*(wins-losses)/n,ci95=np.percentile(dist,[2.5,97.5]).round(4).tolist(),p=exact(wins,losses),delta_task={k:int(v.sum()) for k,v in z.items()})
def report(kind,rs):
 lines=[]
 for variant in sorted(set(q['variant']for q in rs)):
  p=[q for q in rs if q['variant']==variant]
  for t in ['all']+tasks:
   a=[q for q in p if t=='all' or q['task']==t]
   if not a:continue
   s=sum(q['full']for q in a)
   lines.append(dict(study=kind,variant=variant,task=t,n=len(a),**{'E'+str(k):sum(q['events']>=k for q in a)for k in [1,2,3,4,5,6,7,10,12]},E12_no_over6=sum(q['full']and q['peak']<=6 for q in a),peak_med_N=med(q['peak']for q in a),max_N=round(max(q['peak']for q in a),6),passed_time_med_s=med(q['steps']*.002 for q in a if q['full']),IK_failed_trials=sum(q.get('details',{}).get('ikfail',0)>0 for q in a),wilson95_pct=wilson(s,len(a)),failures=dict(C.Counter(q['failure'] for q in a if q['failure']))))
 return lines
def flatten(k,q):
 common=dict(study=k)
 for f in ['i','task','scene','variant','events','steps','full','failure','peak','end_tcp_mm','end_force','above6ms','over6_ms','max_angle','arm_tick','switch_tick','move_tick','engage','wave_sha','trace_sha256','receipt_sha256','plan_sha','origin','parent','assigned_mm','at_e2_mm','at_e4_mm']:
  if f in q:common[f]=q[f]
 for f in ['opening','audit','details']:
  if q.get(f):
   for kk,v in q[f].items():common[f+'_'+kk]=v
 return common
base=read('native_receipts.json')
assert all(base[k]['status']['state']=='settled' for k in ['cross','position','entry','revoke','align','error','solver'])
cross=base['historical']+base['cross']['rows']
pos=base['position']['rows']+base['entry']['rows']
revoke=base['revoke']['rows']
align=base['align']['rows'];solver=base['solver']['rows'];err=base['error']['rows']
assert all(q['pre_match'] for q in base['cross']['rows'])
for r in group(pos,'N').values():assert r['base_wave_sha']==r['wave_sha'] and r['different_q_tick'] is None and r['different_cmd_tick'] is None
for a,b in [('N','NI'),('A','AI'),('B','BI')]:
 x,y=group(pos,a),group(pos,b)
 for i in range(16):assert x[i]['before_opening']==y[i]['before_opening'] and x[i]['events_log'][:4]==y[i]['events_log'][:4]
for i,r in group(solver,'Replay').items():assert r['wave_sha']==group(align,'RT')[i]['wave_sha']
revs=[q for q in revoke if q['eligible']]
assert all(q['match']for q in revs)and len(revs)==92
export('撤销分叉.csv',sorted(revs,key=lambda r:(r['i'],r['variant'])))
groups={'cross':cross,'station':pos,'align_dev':align,'solver':solver,'bias':err,'bias_rz':base['rzbias']['rows'],'zero_rz':base['rzref']['rows']}
ledger={}
for k in ['cross','position','entry','align','revoke','error','solver','rzbias','rzref']:
 emitted=[q for q in base[k]['rows'] if q.get('origin')!='cross' and q['steps']>0]
 ledger[k]=dict(rollouts=len(emitted),steps=sum(q['steps'] for q in emitted),decisions=sum(q['decisions']for q in emitted))
checks=[json.loads(x)for x in (D/'replay_check.jsonl').read_text(encoding='utf-8-sig').splitlines()if x.strip()]
assert all(q['wave_sha']==q['base_wave_sha']for q in checks)
ledger['calibration']=dict(rollouts=len(checks),steps=sum(q['steps']for q in checks),decisions=sum(q['decisions'] for q in checks))
dev=[paired(align,'FX',v) for v in ['RC','RT','SVI']]+[paired(cross,'SVI',v)for v in ['SS','VV','SV']]+[paired(pos,'E','D'),paired(pos,'NI','N')]
if (D/'paired_receipts.json').is_file():
 new=read('paired_receipts.json')
 assert new['prefixes_confirmed']==128
 for tag in ['transfer','seed']:
  z=new[tag];assert z['status']['state']=='settled'and z['status']['issues']==0
  ledger[tag]=dict(rollouts=len(z['rows']),steps=sum(r['steps']for r in z['rows']),decisions=sum(r['decisions']for r in z['rows']))
  assert ledger[tag]['steps']==z['status']['substeps']
 rs=new['transfer']['rows']+new['seed']['rows'];groups['new128']=rs
 assert len(rs)==512
 primary=[paired(rs,'FX',v) for v in ['RC','RT']]
 u=sorted(primary,key=lambda q:q['p']);u[0]['holm']=min(1,2*u[0]['p']);u[1]['holm']=max(u[0]['holm'],u[1]['p'])
 extras=[paired(rs,a,b)for a,b in [('RZ','RT'),('FX','RZ'),('RZ','RC')]]
 save('配对统计.json',dict(primary=primary,extra=extras,dev=dev,overlap=new['exact_draw_overlap']))
 for v in ['FX','RT','RZ','RC']:
  a=group(rs,v)
  print(v,[sum(q['full'] for q in a.values() if q['task']==task)for task in tasks],sum(q['full'] for q in a.values()),sum(q['full'] and q['peak']<=6 for q in a.values()),med(q['peak']for q in a.values()),max(q['peak']for q in a.values()),C.Counter(q['failure']for q in a.values()))
 print(primary,extras)
else:save('开发配对.json',dev)
lines=[];data=[]
for key,rs in groups.items():
 lines+=report(key,rs)
 data +=[flatten(key,r)for r in sorted(rs,key=lambda r:(r['i'],r['variant']))]
export('整程与分相位.csv',lines);export('逐案对照.csv',data)
ledger['total']={k:sum(q[k]for q in ledger.values())for k in ['rollouts','steps','decisions']}
save('仿真计量.json',ledger)
print(ledger)


