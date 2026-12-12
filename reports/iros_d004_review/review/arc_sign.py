"""Read three matched pull15 K trajectories. Full precision 2 ms data, no controller or integration."""
from pathlib import Path
import hashlib,json
import numpy as np
R=Path('/root/autodl-tmp/iros-d004-20261212')
def read(f):return json.loads(f.read_bytes())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
out={}
for level in ('low','mid','high'):
 k='domain-train-pull15-00-mix_'+level+'_reference'
 p=R/'jobs'/k
 v=read(p/'result.json')
 assert sha(p/'result.json')==read(R/'receipts'/(k+'.json'))['result_sha']
 assert v['trace']==sha(p/'trace.npz')
 with np.load(p/'trace.npz',allow_pickle=False) as f:
  g=f['signals'];x=f['qpos'];q=f['qvel'];u=f['applied'];s=f['sensor']
  start=int(np.flatnonzero(g[:,0]==4)[0]);idx=np.flatnonzero(np.isin(g[:,0],[4,5]));b=g[idx]
  assert np.array_equal(idx,start+np.arange(len(idx))) and np.allclose(np.linalg.norm(b[:,8:11],axis=1),b[:,2],atol=1.e-9)
  if level=='low':reference=(x.copy(),q.copy(),u.copy(),s.copy())
  first=[]
  for a,ref in zip((x,q,u,s),reference):
   n=min(len(a),len(ref));j=np.flatnonzero((a[:n]!=ref[:n]).any(1));first.append(int(j[0]) if len(j) else None)
  points=np.unique(np.r_[np.arange(0,len(idx),10),len(idx)-1,np.argmax(b[:,2]),np.argmax(b[:,1])])
  out[level]=dict(root=v['root'],trace=v['trace'],full=v['full'],E=v['events'],sw=v['sw'],start=start,
    first_diff_from_low_qpos_qvel_applied_sensor=first,mu=v['realized']['frictionloss_Nm'],damping=v['realized']['damping_Nms_rad'],
    max_error_mm=float(b[:,2].max()*1000),peak_N=float(b[:,1].max()),
    columns=['time_after_first_loaded_sample_s','door_angle_deg','tangent_mm','radial_mm','vertical_mm','norm_mm','net_N'],
    samples=np.column_stack([.002*points,b[points,3],1000*b[points,8:11],1000*b[points,2],b[points,1]]).tolist())
assert len({z['root']for z in out.values()})==len({z['damping']for z in out.values()})==1
print(json.dumps(out,allow_nan=False))
