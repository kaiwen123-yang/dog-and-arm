"""D001 H2 bounded fine-tuning on fresh native train clips, old-train rehearsal, disjoint calibration & evaluation."""
from native2 import *
from scripts.mm10.learning10 import coefs
A=T/'h2';UP2=1024
def state(phase,**kw):
 r=dict(at=now(),pid=os.getpid(),state=phase,**kw);put(A/'state.json',r);print(r,flush=True)
def items(split):
 for name in ('native1','native2'):
  folder=T/name;plan=read(folder/'plan.json')
  for key in sorted(plan['batches'][0] if name=='native1' else plan['scenes']):
   if key.startswith(split+'-'):yield folder/key,plan['scenes'][key]
def collect(split):
 pack=[]
 for folder,s in items(split):
  r=read(folder/'result.json')
  assert r['root']==fingerprint(s) and r['split']==split and r['plan']==rt.sha(folder.parent/'plan.json') and r['trace']==rt.sha(folder/'trace.npz')
  with np.load(folder/'trace.npz',allow_pickle=False) as f:
   x=f['x'];y=f['y'];n=len(x)
   assert n==len(y)==r['frames'] and np.array_equal(f['ticks'],5*np.arange(n)) and np.isfinite(y).all() and np.isfinite(x).all()
   h=np.maximum(0,np.arange(n)[:,None]+OFF);assert (h<=np.arange(n)[:,None]).all()
   meta=dict(root=r['root'],n=n,task=r['task'],trace=r['trace'])
   if split!='train':meta.update(visibility=f['visibility'],distance=f['distance'],phase=f['score_only'])
   pack.append((meta,torch.from_numpy(x[h]),torch.from_numpy(y)))
 assert len(pack)=={'train':32,'cal':12,'validation':16}[split]
 return pack
def wait_for(split):
 while not all((p/'result.json').exists() for p,_ in items(split)):
  q=read(T/'native2/state.json')
  assert q['state'] in ['started','running'] and Path('/proc/%d'%q['pid']).exists(),q
  time.sleep(5)
def model(folder,seed):
 p=folder/f'{seed}.pt';assert rt.sha(p)==read(folder/f'{seed}.progress.json')['sha']
 z=torch.load(p,map_location='cpu',weights_only=True);m=head();m.load_state_dict(z['model']);m.eval()
 return m,z
def train2():
 pack=collect('train');x=torch.cat([a[1] for a in pack]);y=torch.cat([a[2] for a in pack])
 xo,yo,io,m=data(range(4));assert m==read(D/'plan.json')['train']
 plan=read(A/'plan.json');seal(A/'train.json',dict(n=len(x),roots=[p[0] for p in pack],parent=rt.sha(A/'plan.json')))
 for seed in SEEDS:
  net,z=model(D,seed);net.train();rng=torch.Generator().manual_seed(seed+1)
  opt=torch.optim.AdamW(net.parameters(),lr=.00012);u=0;losses=[]
  p=A/f'{seed}.pt'
  if p.exists():
   prev=torch.load(p,map_location='cpu',weights_only=True)
   assert prev['manifest']==rt.sha(A/'train.json') and prev['seed']==seed
   net.load_state_dict(prev['model']);rng.set_state(prev['rng']);opt.load_state_dict(prev['opt']);u=prev['updates'];losses=prev['losslog']
  state('refit',seed=seed,n=len(x))
  while u<UP2:
   a=torch.randint(len(y),(128,),generator=rng);b=torch.randint(len(yo),(128,),generator=rng)
   xx=torch.cat([x[a],xo[io[b]]]);yy=torch.cat([y[a],yo[b]])
   pred=decode(net,xx,z)
   # Robust separable distance with fixed units. No privileged sampling selectors.
   err=(pred-yy)/torch.tensor([.010,.010,.0174533,.012,.012,.012])
   loss=(torch.sqrt(1+err.square())-1).mean()
   opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1,error_if_nonfinite=True);opt.step();u+=1
   if u%128==0:
    losses.append([u,float(loss.detach())])
    with torch.no_grad():anchor=decode(net,x[:32],z)
    start=z['final'];end=hashlib.sha256(b''.join(t.detach().numpy().tobytes() for t in net.parameters())).hexdigest()
    assert start!=end
    atomic(p,dict(seed=seed,updates=u,manifest=rt.sha(A/'train.json'),model=net.state_dict(),opt=opt.state_dict(),rng=rng.get_state(),losslog=losses,anchor=anchor,init=start,final=end,**{k:z[k] for k in ('mx','sx','my','sy')}))
    put(A/f'{seed}.progress.json',dict(at=now(),pid=os.getpid(),n=len(x),updates=u,seed=seed,sha=rt.sha(p),loss=losses[-1]))
@torch.no_grad()
def predictions(split):
 pack=collect(split)
 for family,folder in [('H1',D),('H2',A)]:
  ps=[]
  for seed in SEEDS:
   m,z=model(folder,seed)
   arr=[decode(m,x,z).numpy() for meta,x,y in pack];assert all(np.isfinite(p).all() for p in arr)
   ps.append(arr);yield family+'-'+str(seed),pack,arr
  yield family+'-mean',pack,[np.mean(q,axis=0) for q in zip(*ps)]
def residual(y,p):
 e=p-y;return np.c_[np.linalg.norm(e[:,:2],axis=1)*1000,np.abs(np.rad2deg(e[:,2])),np.linalg.norm(e[:,3:],axis=1)*1000]
def first(p,x):
 # Screening proxy at exposure cadence only. No authority to grant a real command.
 o=x[:,-1,64:116].numpy();speed=o[:,35:39]@coefs()
 ok=(np.linalg.norm(p[:,:2],axis=1)<.006)&(abs(p[:,2])<np.deg2rad(.65))&(abs(speed)<.005)&(abs((o[:,-3:]*o[:,-6:-3]).sum(1))<np.deg2rad(.5))&(x[:,-1,116].numpy()>.02)
 return next((i for i in range(10,len(ok)) if ok[i-10:i+1].all()),None)
@torch.no_grad()
def verify():
 x=collect('train')[0][1]
 for seed in SEEDS:
  m,z=model(A,seed)
  assert z['manifest']==rt.sha(A/'train.json') and z['updates']==UP2 and torch.equal(decode(m,x[:32],z),z['anchor'])
 put(A/'reload.json',dict(at=now(),pid=os.getpid(),sha=[rt.sha(A/f'{s}.pt') for s in SEEDS],exact=3))
def calibration():
 out={}
 for name,pack,arr in predictions('cal'):
  roots=[]
  for (meta,x,yt),p in zip(pack,arr):
   mask=np.linalg.norm(p[:,:2],axis=1)<.05;e=residual(yt.numpy(),p)
   roots.append(dict(root=meta['root'],max_error=e[mask].max(0).tolist() if mask.any() else None,n=int(mask.sum())))
  vals=[v['max_error'] for v in roots if v['n']]
  out[name]=dict(roots=roots,maximum=np.max(vals,axis=0).tolist() if vals else None,observed=len(vals))
 seal(A/'calibration.json',out)
def validate():
 cal=read(A/'calibration.json');out={}
 for name,pack,arr in predictions('validation'):
  detail=[];masks={};yall=[];pall=[];passed=[];limit=cal[name]['maximum']
  for (meta,x,yt),p in zip(pack,arr):
   y=yt.numpy();v=meta['visibility'][:,1];dist=meta['distance'];err=residual(y,p);j=first(p,x)
   prednear=np.linalg.norm(p[:,:2],axis=1)<.05
   near=np.linalg.norm(y[:,:2],axis=1)<.05
   covered=bool(np.all(err[prednear]<=np.asarray(limit))) if prednear.any() and limit else None
   if covered is not None:passed.append(covered)
   event=None if j is None else dict(tick=j*5,phase=int(meta['phase'][j]),early=bool(meta['phase'][j]<2),outside=bool(np.linalg.norm(y[j,:2])>.020 or abs(y[j,2])>np.deg2rad(2)),error=err[j],distance_m=dist[j],visible=int(v[j]))
   detail.append(dict(root=meta['root'],task=meta['task'],first_proxy=event,within_cal=covered,near=score(p[near],y[near])))
   mask=dict(all=np.ones(len(v),bool),near=near,none=v==0,partial=(v>0)&(v<5),all5=v==5,lt5mm=dist<.005,mm5_50=(dist>=.005)&(dist<.05),mm50_150=(dist>=.05)&(dist<.15),ge150mm=dist>=.15)
   for task in ['pull15','pull25','push15','push25']:mask[task]=near&(meta['task']==task)
   for k,m in mask.items():masks.setdefault(k,[]).append(m)
   yall.append(y);pall.append(p)
  y=np.vstack(yall);p=np.vstack(pall);sub={k:score(p[np.concatenate(v)],y[np.concatenate(v)]) for k,v in masks.items()}
  hits=[d['first_proxy'] for d in detail if d['first_proxy'] is not None]
  out[name]=dict(summary=sub,roots=detail,cal_limit=limit,covered=sum(passed),eligible=len(passed),proxy=dict(n=len(detail),trigger=len(hits),early=sum(t['early'] for t in hits),outside=sum(t['outside'] for t in hits)))
 put(A/'validation.json',out)
def main():
 A.mkdir(exist_ok=True)
 with open(A/'writer.lock','a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  try:
   rootmap={k:[fingerprint(s) for _,s in items(k)] for k in ['train','cal','validation']}
   assert len(set(sum(rootmap.values(),[])))==60
   spec=dict(code=rt.sha(__file__),h1=rt.sha(D/'plan.json'),source=rt.source(),collect=[rt.sha(T/d/'plan.json') for d in ('native1','native2')],roots=rootmap,steps=UP2,seeds=list(SEEDS),mix='128 fresh train:128 H1 rehearsal per step',cal='componentwise worst error over predicted-near frames then maximum over observed calibration roots; diagnostic only',proxy='11 consecutive exposures, public inputs only. Not full 50Hz permission',metrics='body x,y mm, yaw deg, handle xyz mm. visibility verified grip samples 0-5. Never use visibility for policy.')
   seal(A/'plan.json',spec)
   if (A/'complete.json').exists():return
   def child(k):sp.run([sys.executable,'-B',__file__,k],check=True)
   state('waiting_train');wait_for('train')
   if not (A/'reload.json').exists():train2();child('verify')
   state('waiting_cal',updates=UP2*3);wait_for('cal')
   if not (A/'calibration.json').exists():child('calibration')
   state('waiting_validation',updates=UP2*3);wait_for('validation');child('validate')
   o=read(A/'validation.json')
   delta=[o[f'H2-{s}']['summary']['near']['p95'][0]-o[f'H1-{s}']['summary']['near']['p95'][0] for s in SEEDS]
   end=dict(at=now(),pid=os.getpid(),updates=UP2*3,sha=rt.sha(A/'validation.json'),delta_xy_p95_mm=delta,decision='diagnose; no expansion' if max(delta)>=0 else 'fresh paired control required; no standalone closing')
   put(A/'complete.json',end);state('complete',updates=UP2*3,delta=delta)
  except BaseException:
   state('inspect',error=traceback.format_exc());raise
if __name__=='__main__':
 if len(sys.argv)==1:main()
 else:{'verify':verify,'calibration':calibration,'validate':validate}[sys.argv[1]]()
