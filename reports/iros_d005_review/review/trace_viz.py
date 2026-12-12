"""Small time-series extraction from existing D005 and D002 logs. No commands or simulation."""
import os,json,hashlib,numpy as np
from pathlib import Path
from scipy.spatial.transform import Rotation
F,R,V=[Path(os.environ[k]) for k in ('F','R','V')]
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def data(d):
 r=read(d/'result.json')
 assert sha(d/'trace.npz')==r['trace']
 with np.load(d/'trace.npz',allow_pickle=False)as f:
  return r,{k:f[k]for k in f.files}
def get(run,sub):
 v=F/'jobs'/run;summary=read(v/'result.json')
 assert sha(v/'result.json')==read(F/'receipts'/(run+'.json'))['result_sha']
 r,a=data(v/sub)
 assert r in summary['rows']
 if r['origin']:
  h,b=data(v/'prefix')
  assert h==summary['shared']
  for k in a:a[k]=np.concatenate((b[k][:-1] if k in ('qpos','qvel') else b[k],a[k]))
 return r,a
out={}
for i in (5,8):
 j=read(R/'src/panel.json')['K'][i]
 o,x=data(V/j['origin']/j['key'])
 r,y=get(f'frozen{i:02}','forward')
 variants={'K':(o,x),'joint':(r,y)}
 for tag in ['arm','no_leg','no_wheel']:
  variants[tag]=get(f'ab{i:02}_'+tag,tag)
 ref=r['sw']
 out[i]={'sw':ref,'event_start':r['event_log'][3]['end_step']*.002,'trigger_s':(ref+55)*.02}
 for tag,(u,z) in variants.items():
  assert u['root']==r['root'];g=z['signals'];l=g[np.isin(g[:,0],[4,5])]
  ids=np.where(np.isin(g[:,0],[4,5]))[0]
  sel=np.unique(np.r_[ids[::10],ids[-1],ids[np.argmax(l[:,1])],ids[np.argmax(l[:,2])]])
  w=g[sel]
  out[i][tag]=dict(trace=u['trace'],steps=u['steps'],events=u['events'],time_s=(sel*.002).round(3).tolist(),tcp_mm=(w[:,2]*1000).round(6).tolist(),door_deg=w[:,3].round(4).tolist(),force_N=w[:,1].round(5).tolist(),et_mm=(1000*w[:,8]).round(5).tolist(),radial_mm=(1000*w[:,9]).round(5).tolist())
 a,b=variants['arm'][1],variants['joint'][1]
 n=min(len(a['applied']),len(b['applied']))
 k=np.arange(ref-24,min(n,ref+325))
 def pitch(q):return Rotation.from_quat(np.roll(q[k,3:7],-1,axis=1)).as_euler('ZYX',degrees=True)[:,1]
 diff=b['sensor'][k]-a['sensor'][k]
 dq=b['qpos'][k]-a['qpos'][k]
 out[i]['motion']=dict(time_s=(k*.02).round(3).tolist(),force_proxy=b['aux'][k,4].round(4).tolist(),gate=b['aux'][k,6].round(4).tolist(),
   command4=(b['aux'][k,13:17]*1000).round(5).tolist(),xy_mm=(np.linalg.norm(dq[:,:2],axis=1)*1e3).round(4).tolist(),
   height_mm=(dq[:,2]*1e3).round(4).tolist(),pitch_delta=(pitch(b['qpos'])-pitch(a['qpos'])).round(6).tolist(),
   leg_deg=np.rad2deg(np.abs(diff[:,:12]).max(1)).round(4).tolist(),arm_deg=np.rad2deg(np.abs(diff[:,16:22]).max(1)).round(4).tolist(),
   wheel_rad=np.abs(diff[:,35:39]).max(1).round(6).tolist())
print(json.dumps(out,allow_nan=False))
