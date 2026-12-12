"""Observed movement diversity on existing D002-K and D003 recover trajectories, read-only."""
import os,hashlib,json,itertools
from pathlib import Path
import numpy as np
V,W=map(lambda k:Path(os.environ[k]),('V','W'))
def span(x):return np.round(np.rad2deg(np.ptp(x,axis=0)),5).tolist()
rows=[];traces={}
for base in (V/'reg1',V/'newpanel',W/'recovery'):
 for d in sorted(base.glob('dev-*')):
  if not d.name.endswith(('_K','_recover')):continue
  r=json.loads((d/'result.json').read_bytes());f=d/'trace.npz'
  assert hashlib.sha256(f.read_bytes()).hexdigest()==r['trace']
  with np.load(f,allow_pickle=False) as z:
   s=z['sensor'];g=z['signals'];c=z['control'];u=z['applied']
  assert np.array_equal(s[1:,68:75],u[:-1,2:])
  ph=g[::10,0];assert len(ph)==len(s)
  q=s[:,16:22].astype(float);dq=s[:,39:45].astype(float)
  sw=r['sw'];assert c[sw,3]==4
  rec=dict(panel=base.name,key=d.name,task=r['task'],root=r['root'],load=r['job']['load'],full=r['full'],trace=r['trace'],spans={})
  for label,mask in [('approach',ph<2),('reach_grasp',(ph==2)|(ph==3)),('open_hold',(ph==4)|(ph==5)),('release_exit',ph>5)]:
   if mask.sum()<2:continue
   rec['spans'][label]=dict(n=int(mask.sum()),range_deg=span(q[mask]),peak_deg_s=np.round(np.rad2deg(np.abs(dq[mask]).max(0)),4).tolist(),path_deg=float(np.rad2deg(np.linalg.norm(np.diff(q[mask],axis=0),axis=1).sum())))
  traces[(base.name,d.name)]=q[sw:sw+51]
  assert len(traces[(base.name,d.name)])==51
  rows.append(rec)
def med(rows,key):return np.round(np.median([r['spans'][key]['range_deg'] for r in rows],0),4).tolist()
groups={}
for task in ['pull15','pull25','push15','push25']:
 cases=[r for r in rows if r['task']==task]
 points=np.stack([traces[(r['panel'],r['key'])] for r in cases])
 distances=[float(np.rad2deg(np.mean((a-b)**2)**.5)) for a,b in itertools.combinations(points,2)]
 groups[task]=dict(n=len(cases),roots=len(set(r['root'] for r in cases)),open_first_second_pairwise_joint_rms_deg=[min(distances),float(np.median(distances)),max(distances)],range_deg_median={k:med(cases,k) for k in ['approach','reach_grasp','open_hold']})
print(json.dumps(dict(units='Angles degrees in J1..6. Frozen E1/E2, E3/E4 and E5/E6 sample groups. First second is the common template start to +1.00 s inclusive. Pairwise RMS averages across six joints and 51 times. Endpoints and phases differ, do not compare whole-path lengths of early exits as skills.',groups=groups,rows=rows),allow_nan=False))
