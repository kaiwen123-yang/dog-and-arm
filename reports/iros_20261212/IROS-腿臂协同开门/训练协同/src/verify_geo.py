"""Hash, per-step event and logged observation cross-check. No physics calls."""
import sys,json,hashlib,os
from pathlib import Path
import numpy as np
from learning.multimodal.judge import PHASES
T=Path(os.environ['T'])
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def verify(folder):
 plan=read(folder/'plan.json');digest=sha(folder/'plan.json');out=[];tot=0
 assert digest==read(folder/'state.json')['plan']
 for key in sum(plan['batches'],[]):
  d=folder/key
  if not (d/'result.json').exists():continue
  z=read(d/'result.json');assert z['key']==key and z['plan']==digest==read(d/'issued.json')['plan']
  assert z['trace']==sha(d/'trace.npz')
  with np.load(d/'trace.npz') as f:
   assert all(np.isfinite(f[m]).all() for m in f.files)
   a=f['control'];b=f['signals'];h=f['exposure'];u=f['applied']
   assert len(a)==len(u)==z['decisions']==z['hidden_invariance'] and len(b)==z['steps']
   assert len(f['qpos'])==len(f['qvel'])==len(a)+1
   assert np.array_equal(a[:,-9:].astype('f'),u.astype('f'))
   assert np.array_equal(a[:,0],np.arange(len(a))) and np.array_equal(h[:,0],5*np.arange(len(h)))
   assert z['full']==(len(z['event_log'])==z['events']==12 and not z['first_failure'])
   assert [e['phase'] for e in z['event_log']]==list(PHASES[:z['events']])
   prior=0
   for phase,event in enumerate(z['event_log']):
    end=event['end_step'];assert end>prior and np.all(b[prior:end,0]==phase) and abs(end*.002-event['time_s'])<1e-6
    prior=end
   assert np.all(b[prior:,0]==z['events'])
   load=(b[:,0]==4)|(b[:,0]==5)
   if z['full']:assert np.max(b[load,1])<=6 and np.max(b[load,2])<=.005
   assert abs(b[:,1].max()-z['peak'])<1e-8
   e=z['entry'];summary={}
   if e is not None:
    k=e['tick'];assert a[k,3]==1 and np.array_equal(h[-1,3:9],a[k,12:18])
    assert a[k,1]==e['phase'] and np.all(h[-11:,1]==1)
    y=a[k,12:18];est=a[k,6:12]
    err=lambda p:np.array([1000*np.linalg.norm(p[:2]-y[:2]),abs(np.rad2deg(p[2]-y[2])),1000*np.linalg.norm(p[3:]-y[3:])])
    h1,h2=h[-1,15:].reshape(2,3,6).mean(1)
    region=np.isin(a[:,1],[4,5]);pos=np.linalg.norm(a[:,6:8]-a[:,12:14],axis=1)
    summary=dict(permit=k,early=e['early'],outside=e['outside'],gate_err=err(est).tolist(),h1=err(h1).tolist(),h2=err(h2).tolist(),load_max_xy_mm=float(pos[region].max()*1000) if region.any() else None)
   out.append(dict(key=key,task=z['task'],steps=len(b),decisions=len(a),events=z['events'],full=z['full'],failure=z['failure'],peak=z['peak'],max_tcp_mm=float(1000*b[load,2].max()) if load.any() else None,**summary));tot+=len(b)
 return dict(plan=digest,steps=tot,full=sum(t['full'] for t in out),n=len(out),data=out)
if __name__=='__main__':print(json.dumps(verify(T/sys.argv[1])))
