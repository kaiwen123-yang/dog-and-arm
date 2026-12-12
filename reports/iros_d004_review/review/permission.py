"""Offline timing audit on one registered nominal trace per new root.
Coordinates and velocities from the simulator are used only to score existing actions.
"""
import numpy as np,json,hashlib
from pathlib import Path
from scripts.mm10.learning10 import coefs
R=Path('/root/autodl-tmp/iros-d004-20261212')
def get(f):return json.loads(f.read_bytes())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
table=[]
for root in sorted((R/'jobs').glob('domain-*-00-nominal')):
 if not root.name.startswith(('domain-train-','domain-dev-')):continue
 rec=get(R/'receipts'/(root.name+'.json'))
 assert rec['result_sha']==sha(root/'result.json')
 r=get(root/'result.json');permit=r['entry']['tick'];end=r['event_log'][1]['end_step']
 assert sha(root/'trace.npz')==r['trace']
 with np.load(root/'trace.npz',allow_pickle=False) as z:
  h=z['sensor'].astype(float);v=z['qvel'];c=z['control'];sig=z['signals']
 assert np.flatnonzero(c[:,7]>0)[0]==permit and bool(10*permit<end)==r['entry']['early']
 idx=np.arange(permit-50,permit+1)
 enc=np.abs(h[idx,35:39]@coefs())*1e3
 actual=np.linalg.norm(v[idx,:2],axis=1)*1e3
 yaw=abs(np.sum(h[idx,49:52]*(-h[idx,46:49]),axis=1))*180/np.pi
 delta=20*permit-2*end
 table.append(dict(job=root.name,root=r['root'],trace=r['trace'],permit_tick=permit,E1_step=r['event_log'][0]['end_step'],E2_step=end,
    permit_minus_E2_ms=delta,frames=int(c[idx,5].sum()),max_encoder_speed_mm_s=float(max(enc)),peak_actual_mm_s=float(max(actual)),
    actual_over_5mm_s=int((actual>=5.).sum()),encoder_over_5mm_s=int((enc>=5.).sum()),max_gyro_deg_s=float(max(yaw)),
    min_support=bool(sig[int(idx[0])*10:permit*10,17].all()),full=r['full']))
assert len(table)==8
print(json.dumps(table,allow_nan=False))
