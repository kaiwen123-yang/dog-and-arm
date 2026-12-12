"""D005 offline audit of activation and physical consequences. No actor calls and no stepping.
After sourcing D005 src/env.sh run python -B causal_joint.py > causal_joint.json.
"""
import json,hashlib,os
from pathlib import Path
import torch,numpy as np
from scipy.spatial.transform import Rotation
from force_data import onboard
from force_run import reload_model, predict
F=Path(os.environ['F']);R=Path(os.environ['R']);V=Path(os.environ['V'])
def get(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def first(v):
 i=np.flatnonzero(v)
 return int(i[0]) if len(i) else None
def absmax(a):return float(np.abs(a).max())
def sealed(name):
 d=F/'jobs'/name
 rec=get(F/'receipts'/(name+'.json'))
 assert rec['result_sha']==sha(d/'result.json')and rec['issued_sha']==sha(d/'issued.json')
 job=get(d/'issued.json')
 assert job['decision_sha']==sha(F/'src/decision.json') and job['spec_sha']==sha(d/'spec.json')
 assert job['wave_sha']==sha(F/'plans'/job['wave'])
 return d,get(d/'result.json')
def trace(d,h):
 assert sha(d/'trace.npz')==h
 with np.load(d/'trace.npz',allow_pickle=False) as z:return {k:z[k] for k in z.files}
def merge(name,mid):
 d,r=sealed(name)
 row=get(d/mid/'result.json')
 assert row in r['rows'] and row['id']==mid
 x=trace(d/mid,row['trace'])
 if row['origin']>0:
  par=r.get('prefix_from',name)
  pd,pr=sealed(par);base=get(pd/'prefix'/'result.json')
  assert base==pr['shared']==r['shared'] and row['origin']==base['steps']
  z=trace(pd/'prefix',base['trace'])
  for key in x:
   pre=z[key]
   if key in ('qpos','qvel'):
    assert np.array_equal(pre[-1],x[key][0])
    pre=pre[:-1]
   x[key]=np.concatenate([pre,x[key]])
 n=len(x['control'])
 assert n==row['decisions']==row['hidden_invariance'] and len(x['signals'])==row['steps']
 assert np.array_equal(x['control'][:,-9:].astype('f'),x['applied'])
 assert np.array_equal(x['sensor'][1:,52:75],x['low'][:-1,-23:])
 assert np.array_equal(x['low'][:,-23:-7],x['low'][:,30:46].clip(-1,1).astype('f'))
 assert np.array_equal(x['control'][:,1],x['signals'][::10,0])
 return row,x
def check_summary(v,x):
 g=x['signals'];a=x['aux'];m=np.isin(g[:,0],[4,5]);b=g[m]
 assert abs(float(b[:,1].max())-v['loaded_peak'])<1.e-7
 assert abs(float(b[:,2].max()*1e3)-v['max_tcp_mm'])<1.e-7
 assert v['full']==(len(v['event_log'])==12 and v['events']==12 and not v['failure'])
 e=v['event_log'];t=[z['end_step'] for z in e]
 assert all(g[j-1,0]==i for i,j in enumerate(t))
 lag=v['entry']['tick']*20-2*t[1];assert (lag<0)==v['early']
 if v['full']:
  assert np.all(b[:,1]<=6) and np.all(b[:,2]<=.005) and int(t[-1])==v['steps']
  assert np.all(b[:,4]<=.020) and np.all(b[:,5]<=2.)
 slip=np.nan_to_num(np.hypot(x['wheel'][m,4:8],x['wheel'][m,8:12]))
 return dict(root=v['root'],name=v['id'],full_start=v['from_zero'],trace=v['trace'],e12=v['full'],events=len(e),times=[round(2*k*.001,3) for k in t],
  cause=v['violations'],earliness_ms=-lag,peak_N=float(b[:,1].max()),max_tcp_mm=float(b[:,2].max()*1000),min_margin_mm=5-float(b[:,2].max()*1000),
  max_station_mm=float(b[:,4].max()*1000),max_heading_deg=float(b[:,5].max()),slip_mm_s=absmax(slip)*1e3,
  support_lost=int((b[:,17]==0).sum()),pair_interrupted=int((b[:,6]==0).sum()),clipped_low=v['low_clip_ticks'],degree=float(b[-1,3]),max_pre_force_N=v['pre_E4_peak'],
  gate_max=float(a[:,6].max()),indices=dict(positive_gate=first(a[:,6]>0),posture=first(np.any(x['low'][:,:2]!=0,axis=1)),wheel_on_load=first(np.isin(g[::10,0],[4,5])&np.any(x['applied'][:,:2]!=0,axis=1))))
def compare(x,y):
 n=min(len(x['applied']),len(y['applied']))
 g=x['signals'][:n*10:10,0];k=y['signals'][:n*10:10,0]
 m=np.flatnonzero(np.isin(g,[4,5]) & np.isin(k,[4,5]))
 assert len(m)
 def delta(key):return x[key][m]-y[key][m]
 def firstdiff(key,j=slice(None)):
  size=min(len(x[key]),len(y[key]))
  return first((x[key][:size,j]!=y[key][:size,j]).any(1))
 c=firstdiff('drive')
 q=firstdiff('qpos')
 # The stored substep drive is float32. Use the 64-bit actuator references
 # to find the physical prefix when an early, small command rounds away.
 def targets(a):
  return np.column_stack([a['low'][:n,30:46].clip(-1.,1.),a['control'][:n,-7:]])
 xx,yy=targets(x),targets(y)
 assert np.array_equal(xx.astype('f'),x['low'][:n,-23:]) and np.array_equal(yy.astype('f'),y['low'][:n,-23:])
 full=first(np.any(xx!=yy,axis=1))
 boundary=full if full is not None else n
 assert np.array_equal(x['qpos'][:boundary+1],y['qpos'][:boundary+1])
 assert np.array_equal(x['qvel'][:boundary+1],y['qvel'][:boundary+1])
 assert np.array_equal(x['sensor'][:boundary+1],y['sensor'][:boundary+1]) if full is not None else np.array_equal(x['sensor'][:n],y['sensor'][:n])
 assert np.array_equal(x['signals'][:min(boundary*10,len(x['signals']),len(y['signals']))],y['signals'][:min(boundary*10,len(x['signals']),len(y['signals']))])
 if q is not None:assert full is not None and q>full
 z=delta('sensor');p=delta('qpos')
 def pitch(b):
  return Rotation.from_quat(np.roll(b['qpos'][m,3:7],-1,axis=1)).as_euler('ZYX',degrees=True)[:,1]
 move=np.linalg.norm(p[:,:2],axis=1)
 return dict(common_load_ticks=len(m),first_drive_substep=c,first_q_tick=q,first_target64_tick=full,
  drive32_later_than_state=(c is not None and q is not None and q<c//10),
  first_target64_max_delta=absmax(xx[full]-yy[full]) if full is not None else None,
  first_arm_tick=firstdiff('applied',slice(2,8)),first_wheel_tick=firstdiff('low',slice(-11,-7)),first_leg_tick=firstdiff('low',slice(-23,-11)),
  drive_equal=c is None and len(x['drive'])==len(y['drive']),physical_identical=q is None and len(x['qpos'])==len(y['qpos']),
  max_xy_mm=absmax(move)*1e3,max_dz_mm=absmax(p[:,2])*1e3,max_pitch_deg=absmax(pitch(x)-pitch(y)),leg_angle_delta_deg=absmax(z[:,:12])*180/np.pi,
  arm_angle_delta_deg=absmax(z[:,16:22])*180/np.pi,wheel_speed_delta_rad_s=absmax(z[:,35:39]),gate_difference=absmax(delta('aux')[:,6]))
@torch.inference_mode()
def force(x,v):
 n=len(x['control']);p=x['sensor'].astype(float);c=x['control']
 data=onboard(p[:,:52],p[:,52:75],c[:,2],c[:,3],v['task'])
 data={k:torch.from_numpy(z.astype('f')) for k,z in data.items()}
 m=x['aux'][:,1:4]
 idx=np.flatnonzero(np.any(m!=0,axis=1))
 assert len(idx)>20 and idx.min()>=4
 vec=[]
 for seed in (4101,4102,4103):
  d=R/'jobs'/('force-mixed-train-'+str(seed));j=get(d/'result.json')
  assert sha(d/'result.json')==get(R/'receipts'/(d.name+'.json'))['result_sha']
  a,z=reload_model(d/'body5.pt','body5',j['models']['body5']['sha'],sha(d/'force_plan.json'))
  vec.append(predict(a,data,torch.from_numpy(idx),z).numpy().astype(float))
 err=absmax(np.mean(vec,axis=0)-m[idx])
 assert err<1e-4,err
 return dict(n=len(idx),max_abs_N=err)
def run():
 out={}
 for src in (5,8):
  seq=[(f'joint{src:02}_{j}',key) for j,key in enumerate(('joint','no_legs','no_wheels','clock','analytic'))]
  seq.extend([(f'arm{src:02}','tight'),(f'whole{src:02}','tminus')])
  v,x=merge(*seq[0])
  h=get(R/'src/panel.json')['K'][src]
  d=V/h['origin']/h['key'];k=get(d/'result.json')
  assert k['root']==v['root'] and not k['full'] and k['trace']==v['K_trace']==h['trace']
  a=trace(d,k['trace']);t=first(np.any(a['applied']!=x['applied'][:len(a['applied'])],axis=1))
  assert t>0 and np.array_equal(a['qpos'][:t+1],x['qpos'][:t+1])and np.array_equal(a['sensor'][:t+1],x['sensor'][:t+1])
  assert np.array_equal(a['signals'][:t*10],x['signals'][:t*10]) and np.array_equal(a['image_sha'],x['image_sha'])
  y=out[str(src)]=dict(parent_trace=h['trace'],parent_event=k['events'],prefix_to_K=t,force=force(x,v),joint=check_summary(v,x),controls={})
  for job,key in seq[1:]:
   w,b=merge(job,key)
   assert w['root']==v['root'] and w['K_trace']==v['K_trace']
   y['controls'][key]=dict(summary=check_summary(w,b),joint_delta=compare(x,b))
  assert y['controls']['tminus']['joint_delta']['physical_identical']
 print(json.dumps(out,allow_nan=False))
if __name__=='__main__':run()
