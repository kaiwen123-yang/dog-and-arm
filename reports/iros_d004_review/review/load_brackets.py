"""Read-only within-root screening on 8 x (nominal + 3 load bands). No physics."""
from pathlib import Path
import json,hashlib
import numpy as np
R=Path('/root/autodl-tmp/iros-d004-20261212')
def read(f):return json.loads(f.read_bytes())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def extract(key):
 p=R/'jobs'/key
 rec=read(R/'receipts'/(key+'.json'))
 assert rec['result_sha']==sha(p/'result.json') and rec['issued_sha']==sha(p/'issued.json')
 r=read(p/'result.json')
 assert r['trace']==sha(p/'trace.npz') and r['plan']==sha(p/'domain_plan.json')
 with np.load(p/'trace.npz',allow_pickle=False)as f:
  s=f['signals'];q=f['qpos'];v=f['qvel'];a=f['applied']
 assert r['variant']=='nominal' or r['config']['arm_profile']=='reference'
 b=s[np.isin(s[:,0],[4,5])]
 assert len(b)>0
 idx=int(np.argmax(b[:,2]))
 result=dict(key=key,root=r['root'],task=r['task'],train=r['split']=='train',trace=r['trace'],input=r['variant'],mu=r['config']['frictionloss_Nm'],damping=r['config']['damping_Nms_rad'],E=r['events'],full=r['full'],n=len(b),early=r['entry']['early'],end_angle_deg=float(b[-1,3]),peak_net_N=float(b[:,1].max()),start_tan_mm=float(1000*b[0,8]),end_tan_mm=float(1000*b[-1,8]),max_tcp_mm=float(1000*b[idx,2]),tan_at_max_mm=float(1000*b[idx,8]),rad_at_max_mm=float(1000*b[idx,9]),vertical_at_max_mm=float(1000*b[idx,10]),signed_delta_mm=float(1000*(b[-1,8]-b[0,8])),over_force=bool((b[:,1]>6).any()),over_tcp=bool((b[:,2]>.005).any()),supported=bool((b[:,17]>0).all()),finger_pair=bool((b[:,6]>0).all()))
 return result,q,v,a
out=[]
for side in ('train','dev'):
 for task in ('pull15','pull25','push15','push25'):
  z=[extract(f'domain-{side}-{task}-00-'+variant)for variant in ('nominal','mix_low_reference','mix_mid_reference','mix_high_reference')]
  assert len({r[0]['root']for r in z})==1
  assert len({r[0]['damping']for r in z[1:]})==1
  assert all(np.array_equal(x[:1],y[:1]) for r in z[1:] for x,y in zip(r[1:3],z[0][1:3]))
  assert z[1][0]['mu']<z[2][0]['mu']<z[3][0]['mu']
  for val,*_ in z:out.append(val)
assert len({r['root']for r in out})==8
print(json.dumps(out,allow_nan=False))
