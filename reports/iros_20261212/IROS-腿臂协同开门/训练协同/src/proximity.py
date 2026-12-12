"""P1 auxiliary estimation of TCP-handle distance <= 5 mm from measured proprioceptive history.
Only a retrospective diagnostic. Contact is not identified by encoder proximity.
"""
from native2 import *
from learning.multimodal.sensors import RobotSensors
P=T/'p1';N=1536
def past(p):
 x=np.c_[p[:,16:23],p[:,39:52]].astype('f')
 assert x.shape[1]==20 and np.isfinite(x).all()
 return torch.from_numpy(x[np.maximum(0,np.arange(len(x))[:,None]+np.array([-10,-5,-2,0]))].reshape(-1,80))
def reference(i):
 key=f'clean-{i:04}';s=c.draws('train')[i];r=c.result(key)
 assert r['split']=='train' and s['id']==r['draw'] and r['mode']=='clean' and not r['origin_tick']
 with np.load(c.locked(key,'data.npz')) as f:x=f['x']
 with np.load(c.locked(key,'motion.npz')) as f:a=f['force']
 y=np.linalg.norm(x[:,96:99],axis=1)
 assert np.allclose(y,a[::10,1],rtol=2e-6,atol=2e-7)
 return past(x[:,:52]),y,dict(key=key,physical=fingerprint(s),n=len(y),close=int((y<=.005).sum()),x=r['files']['data.npz'],q=r['files']['motion.npz'])
def observed(folder):
 r=read(folder/'result.json');assert r['trace']==rt.sha(folder/'trace.npz')
 side=r['task'][:-2]
 from contact_probe import model
 m=model(rt.OLD9,side,int(r['task'][-2:]))
 sensor=RobotSensors(m,'p4_grasp')
 with np.load(folder/'trace.npz') as f:
  q,v=f['qpos'],f['qvel'];distance=f['signals'][::10,2]
 p=np.stack([sensor.proprio(q[i],v[i]) for i in range(len(distance))])
 return past(p),distance,dict(key=folder.name,physical=r['root'],n=len(distance),task=r['task'])
def net():return nn.Sequential(nn.Linear(80,64),nn.SiLU(),nn.Linear(64,32),nn.SiLU(),nn.Linear(32,1))
def predict(f,b,x):return f(((x-b['mean'])/b['scale']).clamp(-8,8)).flatten()
def fit(seeds,x,y):
 mean=x.mean(0);scale=x.std(0).clamp_min(.001)
 for seed in seeds:
  torch.manual_seed(seed);rng=torch.Generator().manual_seed(seed);m=net();opt=torch.optim.AdamW(m.parameters(),lr=.001)
  p=P/f'{seed}.pt';u=0;b=dict(mean=mean,scale=scale,seed=seed,plan=rt.sha(P/'plan.json'))
  if p.exists():
   z=torch.load(p,map_location='cpu',weights_only=True);assert z['plan']==b['plan'] and z['seed']==seed
   m.load_state_dict(z['model']);u=z['updates'];opt.load_state_dict(z['opt']);rng.set_state(z['rng'])
  while u<N:
   sel=torch.randint(len(x),(256,),generator=rng);loss=nn.functional.binary_cross_entropy_with_logits(predict(m,b,x[sel]),y[sel])
   opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(m.parameters(),1,error_if_nonfinite=True);opt.step();u+=1
   if u%128==0:
    with torch.no_grad():anchor=predict(m,b,x[:32])
    atomic(p,dict(**b,model=m.state_dict(),opt=opt.state_dict(),rng=rng.get_state(),updates=u,anchor=anchor))
    put(P/f'{seed}.progress.json',dict(updates=u,at=now(),pid=os.getpid(),loss=loss.item(),sha=rt.sha(p)))
def score_set(models,pack):
 rows=[]
 for x,dist,meta in pack:
  y=dist<=.005
  v=np.stack([predict(m,z,x).sigmoid().numpy() for m,z in models])
  for seed,p in zip([*SEEDS,'ensemble'],[*v,v.mean(0)]):
   hit=p>=.95; trigger=np.flatnonzero(np.convolve(hit.astype(int),np.ones(3,dtype=int))[:len(y)]==3)
   k=int(trigger[0]) if len(trigger) else None
   rows.append(dict(key=meta['key'],seed=seed,root=meta['physical'],n=len(y),positives=int(y.sum()),first_tick=k,first_distance_mm=None if k is None else float(1000*dist[k]),false_first=bool(k is not None and not y[k]),tp=int((hit&y).sum()),fp=int((hit&~y).sum()),fn=int((~hit&y).sum()),tn=int((~hit&~y).sum()),brier=float(np.mean((p-y.astype(float))**2))))
 return rows
@torch.no_grad()
def evaluate():
 x=reference(8)[0];models=[]
 for seed in SEEDS:
  p=P/f'{seed}.pt';z=torch.load(p,map_location='cpu',weights_only=True);assert rt.sha(p)==read(P/f'{seed}.progress.json')['sha']
  m=net();m.load_state_dict(z['model']);m.eval()
  assert z['updates']==N and z['plan']==rt.sha(P/'plan.json') and torch.equal(z['anchor'],predict(m,z,x[:32]))
  models.append((m,z))
 cases={};plan=read(P/'plan.json');cases['unseen_clean']=[reference(i) for i in plan['validation']]
 for name in ('entry1','geo1','geo2'):
  if read(T/name/'state.json')['state']!='complete':continue
  cases[name]=[observed(p.parent) for p in sorted((T/name).glob('*/result.json'))]
 seen={r['physical'] for r in plan['train']};res={}
 for k,pack in cases.items():
  roots={v[2]['physical'] for v in pack};assert roots.isdisjoint(seen);seen.update(roots)
  res[k]=score_set(models,pack)
 put(P/'scores.json',dict(at=now(),pid=os.getpid(),exact=3,data=res))
def main():
 P.mkdir(exist_ok=True)
 with open(P/'writer.lock','a') as f:
  fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
  if (P/'complete.json').exists():return
  pack=[reference(i) for i in range(8,40)]
  spec=dict(script=rt.sha(__file__),train=[v[2] for v in pack],validation=list(range(40,52)),threshold=.95,dwell=3,source=rt.source(),input='measured arm and jaw position/rate, gravity, gyro, offsets -10,-5,-2,0. No time, tag, command, contact, image or teacher.',target='distance <= 5mm at the decision, not a grasp or load',seeds=list(SEEDS),steps=N,decision=rt.sha(T/'src/D001.json'))
  assert len(set(v[2]['physical'] for v in pack))==32
  seal(P/'plan.json',spec)
  x=torch.cat([v[0] for v in pack]);y=torch.from_numpy((np.concatenate([v[1] for v in pack])<=.005).astype('f'))
  put(P/'state.json',dict(at=now(),pid=os.getpid(),state='train',n=len(y),positive=int(y.sum())))
  fit(SEEDS,x,y)
  sp.run([sys.executable,'-B',__file__,'audit'],check=True)
  result=dict(at=now(),pid=os.getpid(),state='complete',updates=len(SEEDS)*N,n=len(y),positive=int(y.sum()),scores=rt.sha(P/'scores.json'))
  put(P/'complete.json',result);put(P/'state.json',result);print(result)
if __name__=='__main__':
 if len(sys.argv)>1:evaluate()
 else:main()
