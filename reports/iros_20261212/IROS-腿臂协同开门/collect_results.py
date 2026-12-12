"""Collect only compact receipts, with complete identities. No Git, simulator, or training changes."""
import os,json,subprocess as sp,hashlib,base64,zlib,sys,datetime
from pathlib import Path
D=Path(__file__).resolve().parent
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
plans={k:json.loads((D/f).read_bytes())|{'plan_hash':sha(D/f)}for k,f in [('cross','plan.json'),('position','position_plan.json'),('revoke','revoke_plan.json'),('align','align_plan.json'),('entry','entry_plan.json'),('error','sensitivity_plan.json'),('solver','solver_plan.json'),('rzbias','rzbias_plan.json'),('rzref','rzref_plan.json')]}
script=r'''
from pathlib import Path
import hashlib,json,zlib,base64
import numpy as np
out={}
d=Path('/root/autodl-tmp/mm10-replan-20261211/jobs')
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def old(k):
 r=read(d/k/'result.json');src=d/k/'motion.npz'
 assert r['job']==k and sha(src)==r['files']['motion.npz']
 with np.load(src,allow_pickle=False) as f:
  a=f['wave'];y=f['trace']
  assert len(a)==r['steps']
  return dict(i=r['i'],scene=r['draw'],parent=sha(src),task=r['task'],events=r['events'],full=r['full_from_start'],failure=r['failure'],
    peak=float(a[:,0].max()),above6ms=int((a[:,0]>6).sum())*2,steps=r['steps'],wave_sha=hashlib.sha256(a.tobytes()).hexdigest(),
    end_force=float(a[-1,0]),end_tcp_mm=float(a[-1,1])*1000,end_xy_mm=float(a[-1,2])*1000,max_angle=float(a[:,3].max()),motion_template=r['group'])
for label,plan in plans.items():
 root=Path('/root/autodl-tmp')/plan['study']
 assert sha(root/'plan.json')==plan['plan_hash']
 for key,h in plan['files'].items():assert sha(root/key)==h
 stats=read(root/'status.json');rows=[]
 for f in sorted((root/'results').glob('*.json')):
  q=read(f);q['receipt_sha256']=sha(f)
  if 'technical'not in q:
   assert q['plan_sha']==stats['identity']==plan['plan_hash'] and f.stem==str(q['i'])+'-'+q['variant']
  rows.append(q)
 out[label]=dict(status=stats,rows=rows)
b=[]
for i in plans['cross']['draws']:
 for g,v in [('strict','SS'),('servo','VV')]:b.append(old(f'truth-b1-{g}-{i:03}')|dict(variant=v))
out['historical']=b
print(base64.b64encode(zlib.compress(json.dumps(out,allow_nan=False).encode())).decode())
'''
r=sp.check_output(['ssh','-o','BatchMode=yes','d54','OPENBLAS_NUM_THREADS=1 nice -n 18 /root/miniconda3/bin/python -B -'],input=('plans='+repr(plans)+'\n'+script).encode())
ans=json.loads(zlib.decompress(base64.b64decode(r)))
for key,plan in plans.items():
 assert all(sha(D/p)==digest for p,digest in plan['files'].items())
 v=ans[key];r=v['rows'];print(key,v['status'])
 if key=='revoke':
  assert sha(D/'revoke_check.jsonl')==plan['preflight_sha256']
  r.append(json.loads((D/'revoke_check.jsonl').read_bytes())|dict(job='3:P',origin='calibration',receipt_sha256=sha(D/'revoke_check.jsonl')))
 if key=='align':
  assert sha(D/'align_check.jsonl')==plan['preflight_sha256']
  r.append(json.loads((D/'align_check.jsonl').read_bytes())|dict(job='1:RT',origin='calibration',receipt_sha256=sha(D/'align_check.jsonl')))
  r.extend(q|dict(origin='cross') for q in ans['cross']['rows'] if q.get('variant')=='SVI' and q['i']in plan['draws'])
 if v['status']['state']=='settled':
  keys=set((x['i'],x['variant']) for x in r)
  assert keys==set((i,y)for i in plan['draws']for y in plan['variants']) and len(r)==len(keys)
 if 'technical' not in str([list(q) for q in r]):
  if key=='cross':
   for q in r:
    old,=[o for o in ans['historical'] if o['i']==q['i'] and o['variant']==2*q['variant'][0]]
    assert old['wave_sha']==q['base_wave_sha'] and old['parent']==q['parent'] and old['scene']==q['scene']
  for g in plan['variants']:
   rows=[t for t in r if t['variant']==g and t.get('eligible',True)]
   print(g,len(rows),sum(y['events']==12 for y in rows),sum(y['events']>=5 for y in rows),sum(not y.get('pre_match',y.get('match',True))for y in rows),[x['i'] for x in rows if x.get('failure_within500')])
ans['retrieved']=datetime.datetime.now().astimezone().isoformat()
final=all(ans[s]['status']['state']=='settled' for s in plans)
p=D/('native_receipts.json' if final else 'progress.json')
p.write_text(json.dumps(ans,ensure_ascii=False,allow_nan=False,separators=(',',':')),encoding='utf8')
print(p.name)






