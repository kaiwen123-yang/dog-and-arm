"""D002/D003 read-only, no optimization, no actuator command and no policy inference.
After loading stage_env.sh, run python -B nine_frame_audit.py > nine_frame_audit.json
"""
import os,json,hashlib,collections
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from effort_dynamic import integrated
V,W=map(lambda k:Path(os.environ[k]),('V','W'))
def causal(s,active):
 a,b=s[:-1],s[1:]
 return integrated(a[:,16:22],a[:,39:45],a[:,49:52],b[:,16:22],b[:,39:45],b[:,49:52],a[:,68:74],b[:,68:74],active)[1]
def mag(a):return np.linalg.norm(a,axis=1)
def avg8(z):
 s=np.vstack([np.zeros((1,z.shape[1])),z.cumsum(0)])
 return (s[8:]-s[:-8])/8.
def stats(a):
 return dict(n=len(a),mean=float(a.mean()),median=float(np.median(a)),p95=float(np.quantile(a,.95)),maximum=float(a.max()))
def one(d):
 r=json.loads((d/'result.json').read_bytes())
 assert hashlib.sha256((d/'trace.npz').read_bytes()).hexdigest()==r['trace']
 with np.load(d/'trace.npz',allow_pickle=False) as f:
  s=f['sensor'].astype(float);u=f['applied'];q=f['qpos'];v=f['qvel'];g=f['signals']
 n=len(s);assert n==r['decisions'] and len(g)==r['steps'] and (n-1)*10<len(g)<=10*n
 assert np.array_equal(s[1:,68:75],u[:-1,2:]) and np.isfinite(s[:,:75]).all()
 assert np.allclose(np.diff(s[:,-2]),.02,atol=5e-6)
 # k is a pre-decision timestamp, all 9 samples at k-8 through k, all 8 intervals complete.
 # Only consider opening after interpolation is enabled in the reference, before release.
 k=np.arange(8,n);sw=int(r['sw'])
 est=causal(s,np.arange(1,n)>sw)
 for last in [sw+10,sw+45,sw+50,n-1]:
  if 8<=last<n and last>=sw+8:
   tmp=causal(s[last-8:last+1],np.arange(last-7,last+1)>sw)
   assert np.allclose(tmp,est[last-8:last],rtol=1e-8,atol=1e-9)
 # Scoring only below this point. Exclude every 9-frame window crossing a segment boundary.
 g10=g[:10*(n-1)].reshape(n-1,10,-1)
 op=np.isin(g10[:,:,0],[4,5]).all(1)
 keep=np.convolve(op.astype(int),np.ones(8,dtype=int),mode='valid')==8
 keep &= (k>=sw+8)
 idx=k[keep];assert len(idx)
 # Follow D002 observer_check: average the preceding 10 substeps in world axes, rotate
 # using body pose at start of preceding interval. The meter gives the force on the robot.
 R=Rotation.from_quat(np.roll(q[idx-1,3:7],-1,axis=1)).as_matrix()
 truth=(R.transpose(0,2,1)@g10[idx-1,:,14:17].mean(1)[...,None])[...,0]
 last=est[idx-1];smoothed=avg8(est)[keep]
 outputs={}
 for key,a in [('zero',np.zeros_like(last)),('last',last),('mean8',smoothed)]:
  outputs[key]=np.column_stack([mag(a-truth),np.abs(mag(a)-mag(truth)),np.mean(np.abs(a-truth),axis=1)])
 # Validate normalization separately. Zero stays zero in physical/enforced units.
 z=u[idx-1];nonzero=int((np.abs(z[:,:2]).max(1)>1e-7).sum())
 diagnostics=np.column_stack([mag(v[idx,:2])*1e3,np.abs(s[idx,51]),mag(truth)])
 meta=dict(panel=d.parent.name,name=d.name,task=r['task'],root=r['root'],load=r['job']['load'],full=r['full'],steps=len(g),n=len(idx),all9=n-8,nonzero_high_base=nonzero,trace=r['trace'],first=int(idx[0]),last=int(idx[-1]))
 # Negative control: one reference approach per root, prior to reaching, before interpolation.
 if d.name.endswith(('_lo_K','_clean_recover')):
  windows={}
  free=(np.isin(g10[:,:,0],[0,1]) & (g10[:,:,1]<1.e-7)).all(1)
  clean=(np.convolve(free.astype(int),np.ones(8,dtype=int),mode='valid')==8)&(k<sw)
  active=mag(v[k,:2])
  for tag,mask in [('moving',active>.05),('stationary',active<.005)]:
   select=clean&mask
   values=mag(est[k[select]-1])
   assert len(values)>0
   windows[tag]=dict(n=len(values),p95=float(np.quantile(values,.95)),maximum=float(values.max()),over05=int((values>.5).sum()),over1=int((values>1.).sum()),high_nonzero=int((mag(u[k[select]-1,:2])>1e-7).sum()))
  meta['free']=windows
 if not r['full'] and g[-1,1]>6:
  left=len(g)-10*idx[-1]
  meta['first_force_failure']=dict(ms_since_last_observation=int(left*2),terminal_N=float(g[-1,1]),previous_interval_mean_vector_norm_N=float(mag(truth)[-1]),estimated_N=float(mag(last)[-1]),smoothed_N=float(mag(smoothed)[-1]))
 return meta,outputs,diagnostics
cases=[one(d) for parent in (V/'reg1',V/'newpanel',W/'recovery') for d in sorted(parent.glob('dev-*')) if d.name.endswith(('_K','_recover'))]
assert len(cases)==len(set(v['trace'] for v,_,_ in cases))==48
group={}
def summary(rows):
 m=[v for v,_,_ in rows]
 out=dict(trajectories=len(rows),roots=len(set(v['root'] for v in m)),windows=sum(v['n'] for v in m),all9=sum(v['all9'] for v in m),base_nonzero=sum(v['nonzero_high_base'] for v in m))
 diag=np.vstack([d for _,_,d in rows])
 for j,k in enumerate(('actual_xy_mm_s','gyro_local_z_abs','truth_N')):out[k]=stats(diag[:,j])
 for key in ('zero','last','mean8'):
  y=np.vstack([a[key] for _,a,_ in rows])
  out[key]=dict(vector_N=stats(y[:,0]),mag_N=stats(y[:,1]),component_MAE_N=float(y[:,2].mean()),per_trace_vector_mean=stats(np.array([a[key][:,0].mean() for _,a,_ in rows])))
 return out
group['all']=summary(cases)
free=[r for r,_,_ in cases if 'free' in r]
assert len(free)==len({r['root'] for r in free})==16
for key in ('moving','stationary'):
 rows=[r['free'][key] for r in free]
 group['free_'+key]={k:sum(r[k] for r in rows) for k in ('n','over05','over1','high_nonzero')}
 group['free_'+key]['per_root_p95_N']=stats(np.array([r['p95'] for r in rows]))
 group['free_'+key]['max_N']=max(r['maximum'] for r in rows)
for k in ('D002','D003'):
 subset=[t for t in cases if (t[0]['panel']=='recovery')==(k=='D003')]
 group[k]=summary(subset)
 for side in ('push','pull'):
  a=[t for t in subset if t[0]['task'].startswith(side)]
  group[k+'_'+side]=summary(a)
  for load in ('hi','mid','lo'):
   b=[t for t in a if t[0]['load']==load]
   if b:group[k+'_'+side+'_'+load]=summary(b)
print(json.dumps(dict(scope='GEO+K D002 / D003 recovery arm. Simulated, no measured motor current. Full previous 8 x 20ms intervals within open/hold. No optimization. Window statistics overlap within root.',groups=group,rows=[r for r,_,_ in cases]),allow_nan=False))
