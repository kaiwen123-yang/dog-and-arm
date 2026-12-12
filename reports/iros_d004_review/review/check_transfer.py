"""Read only D004 transfer scores and verify their recorded identities. No optimization."""
from pathlib import Path
import statistics as S
import hashlib,json
R=Path('/root/autodl-tmp/iros-d004-20261212')
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def read(f):return json.loads(f.read_bytes())
def job(k):
 d=R/'jobs'/k
 rec=read(R/'receipts'/(k+'.json'))
 assert rec['issued_sha']==sha(d/'issued.json') and rec['result_sha']==sha(d/'result.json')
 return read(d/'result.json')
d=R/'jobs/shifteval-summary';s=job(d.name)
for k,v in s['evidence'].items():assert sha(d/k)==v
native=read(d/'native.json');scores=read(d/'scores.json');gains=read(d/'gains.json')
assert len(native)==s['executed']==16 and len({r['root'] for r in native.values()})==4
old=set()
for tag in ('train','dev'):
 for t in ('pull15','pull25','push15','push25'):
  old.add(job('domain-'+tag+'-'+t+'-00-nominal')['root'])
rows=[]
for k,r in native.items():
 x=job(k);m=x.get('measured',{})
 assert r['root'] not in old and x['trace']==r['trace']==sha(R/'jobs'/k/'trace.npz')
 rows.append(dict(job=k,root=x['root'],trace=x['trace'],early=x['entry']['early'],passed=x['full'],variant=x['variant'],factor=x['factor_verified'],arm=x['arm_verified'],delta_tcp_mm=m.get('tcp_world_max_mm'),mu=x['config']['frictionloss_Nm'],damp=x['config']['damping_Nms_rad']))
out={}
for tag,g in scores.items():
 row={}
 for model in ('body5','body9'):
  agg=g['loaded']
  means={k:S.mean(agg[f'{k}_{model}_{i}']['vector_mean_N']for i in (4101,4102,4103)) for k in ('nominal','mixed')}
  row[model]=dict(**means,windows=agg['analytic']['n'],analytic=agg['analytic']['vector_mean_N'],equal_root_gain=[a['equal_root_gain_N']for a in gains[tag]['loaded'][model]],roots_improved_by_seed=[a['improved']for a in gains[tag]['loaded'][model]])
 out[tag]=row
state=read(R/'status.json')
assert state['terminal']=='drained' and not state['active'] and not state['pending'] and not state['inspect']
print(json.dumps(dict(at=state['at'],terminal=state['terminal'],active=[],pending=[],inspect={},receipt_count=len(state['complete']),physics_steps=state['physics_steps'],updates=state['training_updates'],novel_rows=rows,excluded=s['excluded'],scores=out,sha=s['evidence']),allow_nan=False))
