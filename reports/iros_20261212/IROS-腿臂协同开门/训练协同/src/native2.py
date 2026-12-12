"""No replay of issued jobs. Manager owns state and receipts. Workers keep a recoverable sealed result."""
from learn import *
import concurrent.futures as cf, multiprocessing as mp
from collections import Counter
from contact_probe import n,vn,mj,rev
def fingerprint(s):return rt.key([s['side'],s['goal'],s['perturbation']])
def fresh(name,counts,others=()):
 historical=[c.draws(s) for s in ('train','engineering','diagnostic','dev')]
 historical.extend([read(c.OLD/'splits/train.json'),read(T.parent/'iros-door-transfer-20261212-01a2680e/scenes.json')])
 known={fingerprint(s) for q in historical for s in q};known.update(others)
 out={}
 for part,num in counts.items():
  for i in range(num):
   s=c.scene('iros-01a26974-'+name+'-'+part,i);f=fingerprint(s);assert f not in known;known.add(f)
   out[f'{part}-{i:03}']=s
 return out
def ceiling(maximum):
 mem=dict(x.split() for x in Path('/sys/fs/cgroup/memory.stat').read_text().splitlines())
 if int(mem['anon'])>105*2**30:return 1
 return maximum
def dispatch(folder,plan,func,batches,width):
 folder.mkdir(exist_ok=True)
 with open(folder/'writer.lock','a') as l:
  fcntl.flock(l,fcntl.LOCK_EX|fcntl.LOCK_NB)
  assert os.environ['CUDA_VISIBLE_DEVICES']=='' and rt.source()==read(D/'plan.json')['source'] and read(D/'complete.json')['audit']==rt.sha(D/'audit.json')
  plan.update(scheduler=rt.sha(__file__),base=rev,mm10=rt.source(),decision=rt.sha(T/'src/D001.json'),batches=batches,workers=width)
  seal(folder/'plan.json',plan);digest=rt.sha(folder/'plan.json');done={}
  def refresh(state,**kw):
   rows=list(done.values());d=dict(at=now(),pid=os.getpid(),plan=digest,state=state,done=len(done),steps=sum(r['steps'] for r in rows),decisions=sum(r['decisions'] for r in rows),frames=sum(r['frames'] for r in rows),full=sum(int(r.get('full',False)) for r in rows),denominator=sum(int('full' in r) for r in rows),**kw)
   put(folder/'state.json',d);print(d,flush=True)
  refresh('started')
  try:
   with cf.ProcessPoolExecutor(width,mp_context=mp.get_context('fork')) as pool:
    for batch in batches:
     queue=list(batch);pending={}
     while queue or pending:
      while queue and len(pending)<ceiling(width):
       k=queue.pop(0);assert k not in done
       d=folder/k;d.mkdir(exist_ok=True);marker=d/'issued.json'
       if marker.exists():
        assert read(marker)['plan']==digest and (d/'result.json').exists(),('unresolved',k)
        row=read(d/'result.json');assert row['plan']==digest and row['key']==k and row['trace']==rt.sha(d/'trace.npz')
        done[k]=row;continue
       put(marker,dict(at=now(),key=k,plan=digest));pending[pool.submit(work,func,d,k,plan,digest)]=k
      if pending:
       future=next(cf.as_completed(pending));k=pending.pop(future);done[k]=future.result()
       refresh('running',last=k,active=list(pending.values()))
     assert all(done[k]['frames']>0 and done[k]['steps']>0 for k in batch)
   refresh('complete')
  except BaseException:
   for p in folder.glob('*/result.json'):
    r=read(p);done[r['key']]=r
   refresh('inspect',error=traceback.format_exc());raise
def work(func,d,k,plan,digest):
 put(d/'worker.json',dict(pid=os.getpid(),start=now()))
 try:
  r=func(d,k,plan);r.update(at=now(),key=k,pid=os.getpid(),plan=digest,trace=rt.sha(d/'trace.npz'));put(d/'result.json',r);return r
 except BaseException:
  put(d/'error.json',dict(at=now(),error=traceback.format_exc()));raise
def trace(d,**kw):
 with open(d/'trace.pending','xb') as f:np.savez_compressed(f,**kw)
 (d/'trace.pending').replace(d/'trace.npz')
@torch.no_grad()
def public(model,p,image):
 rgb,z,mask=image
 feat=model.features(torch.as_tensor(np.ascontiguousarray(rgb))[None],torch.as_tensor(np.ascontiguousarray(z)).half().float()[None],torch.as_tensor(np.ascontiguousarray(mask))[None])[0].numpy()
 x=np.r_[feat,p,float(mask.mean())].astype('f');assert x.shape==(117,) and np.isfinite(x).all()
 return x
def target(o):
 a=o['oracle'];return np.r_[a[:2],np.arctan2(a[2],a[3]),a[6:9]].astype('f')
def sample(d,k,plan):
 s=plan['scenes'][k];w=n.World(rt.OLD9,s);n.enable(w,.003)
 assert rt.sha(c.E0)==plan['e0']
 encoder,_=vn.sensors.load_vision(c.E0);cost=Counter();xs=[];ys=[];ticks=[];status=[];visible=[];dist=[]
 try:
  o=w.observe()
  while not o['done'] and w.tick<plan['ticks']:
   if o['image'] is not None:
    assert w.tick==len(xs)*5 and abs(o['image_t']-o['time'])<1e-7
    xs.append(public(encoder,o['p'],o['image']));ys.append(target(o));ticks.append(w.tick);status.append(w.j.i)
    cv=vn.coverage(w.m,w.writer.sensors.scratch,s['side'],w.j.handle,*o['image'][1:]);visible.append([int(cv['center_visible']),int(cv['verified_sample_count'])])
    dist.append(float(np.linalg.norm(ys[-1][3:]-vn.fk(s['side']).pose(o['p'][16:22])[0])))
   if w.tick%100==0:put(d/'progress.json',dict(decisions=w.tick,steps=w.j.steps,pid=os.getpid(),frames=len(xs),at=now()))
   o=n.record_step(w,o,o['expert'].copy(),'teacher',cost)
  assert len(xs) and cost['steps']==w.j.steps and np.isfinite(ys).all()
  trace(d,x=xs,y=ys,ticks=ticks,score_only=status,visibility=visible,distance=dist)
  return dict(root=fingerprint(s),split=k.split('-')[0],task=s['side']+str(s['goal']),steps=w.j.steps,decisions=w.tick,frames=len(xs),events=w.j.i,failure=(w.j.failure or {}).get('reason'),source='P6 trajectory, supervision only')
 finally:w.close()
if __name__=='__main__':
 past=read(T/'native1/plan.json')['scenes'];assert len(list((T/'native1').glob('*/issued.json')))==4
 for k in read(T/'native1/plan.json')['batches'][0]:
  d=T/'native1'/k;assert read(d/'result.json')['trace']==rt.sha(d/'trace.npz') and read(d/'result.json')['steps']==7500
 scenes=fresh('native2',{'train':28,'cal':12,'validation':16},map(fingerprint,past.values()));keys=list(scenes)
 plan=dict(scenes=scenes,ticks=750,e0=read(D/'plan.json')['e0'],kind='P6 supervised clips only',physics='original 2ms judge, 20ms actions, 100ms exposures; OSMesa, clean simulated wrist RGBD, no hardware',input='RGBD latent+proprioception+valid fraction',time='exposure and control pre-action')
 dispatch(T/'native2',plan,sample,[keys[:4],keys[4:28],keys[28:40],keys[40:]],7)
