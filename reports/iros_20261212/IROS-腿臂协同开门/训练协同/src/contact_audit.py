"""Post-hoc re-render on successful GEO1 episodes, no dynamics. This is NOT independent confirmation."""
from native2 import *
from refit import model,A
from verify_geo import verify
B=T/'contact_diag'
@torch.inference_mode()
def rerender(k):
 src=T/'geo1'/k;dest=B/k;dest.mkdir(exist_ok=True);r=read(src/'result.json')
 assert r['trace']==rt.sha(src/'trace.npz') and r['full'] and r['entry']
 if (dest/'result.json').exists():return read(dest/'result.json')
 s=read(T/'geo1/plan.json')['scenes'][k];w=n.World(rt.OLD9,s)
 try:
  sensor=w.writer.sensors;encoder,_=vn.sensors.load_vision(c.E0)
  with np.load(src/'trace.npz') as f:
   q=f['qpos'];v=f['qvel'];control=f['control'];signals=f['signals']
  # Native exposures from first pregrasp through end of release. Add history at the true 10 Hz cadence.
  t0=r['entry']['tick'];stop=r['event_log'][6]['end_step']//10
  x=[];status=[]
  for t in range(t0-25,stop+1,5):
   p=sensor.proprio(q[t],v[t]);image=sensor.image(q[t],v[t])
   x.append(public(encoder,p,image))
   vis=vn.coverage(w.m,sensor.scratch,s['side'],w.j.handle,*image[1:])
   target=control[t,12:18]
   tcp=np.linalg.norm(target[3:]-vn.fk(s['side']).pose(p[16:22])[0])
   assert abs(tcp-signals[10*t,2])<.0005
   status.append(np.r_[t,control[t,1],tcp,vis['verified_sample_count'],vis['center_visible'],target])
   if t%250==0:put(dest/'progress.json',dict(t=t,stop=stop,pid=os.getpid(),frames=len(x),steps=0))
  xx=np.stack(x);ix=np.arange(5,len(x))[:,None]+OFF
  xx=torch.from_numpy(xx[ix]);y=np.array(status[5:])
  outputs=[]
  for folder in (D,A):
   for seed in SEEDS:
    m,z=model(folder,seed);outputs.append(decode(m,xx,z).numpy())
  a=np.stack(outputs);assert not w.tick and not w.j.steps and np.isfinite(a).all()
  trace(dest,measure=y,pred=a)
  r=dict(k=k,task=r['task'],steps=0,parent=r['trace'],frames=len(y),trace=rt.sha(dest/'trace.npz'),at=now())
  put(dest/'result.json',r);return r
 finally:w.close()
def main():
 B.mkdir(exist_ok=True)
 with open(B/'writer.lock','a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  q=verify(T/'geo1');assert q['full']==q['n']==4
  keys=[v['key'] for v in q['data']]
  seal(B/'plan.json',dict(source=q['plan'],code=rt.sha(__file__),check=rt.sha(A/'validation.json'),steps=0,keys=keys,scope='posthoc selected GEO1 successful development trajectories, static native re-renders, no change in control'))
  with cf.ProcessPoolExecutor(3,mp_context=mp.get_context('fork')) as pool:
   results=list(pool.map(rerender,keys))
  rows=[];heads=[]
  for r in results:
   p=B/r['k']/'trace.npz';assert r['trace']==rt.sha(p)
   with np.load(p) as f:rows.append(f['measure']);heads.append(f['pred'])
  a=np.concatenate(rows);o=np.concatenate(heads,axis=1);x=a[:,2];v=a[:,3];truth=a[:,5:11]
  masks={'lt5':x<=.005,'5_50':(x>.005)&(x<=.05),'50_150':(x>.05)&(x<=.15),'over150':x>.15,'blind':v==0,'partial':(v>0)&(v<5),'visible':v==5,'reach':a[:,1]==2,'grasp':a[:,1]==3,'open_hold':np.isin(a[:,1],[4,5])}
  masks.update({'near_none':(x<=.005)&(v==0),'near_some':(x<=.005)&(v>0)})
  report={k:dict(n=int(m.sum()),H1=score(o[:3].mean(0)[m],truth[m]),H2=score(o[3:].mean(0)[m],truth[m])) for k,m in masks.items()}
  put(B/'summary.json',dict(at=now(),steps=0,frames=len(a),roots=results,scores=report))
  print('done',len(a),report['lt5'])
if __name__=='__main__':main()
