"""IROS D001 H1. Frozen wrist embedding + on-board encoders only. Head audit is NOT independent of E0."""
import numpy as np, torch, os, sys, json, time, hashlib, fcntl, subprocess as sp, traceback, datetime
from pathlib import Path
from torch import nn
from scripts.mm10 import runtime10 as rt
from scripts.mm09 import common as c
T=Path(os.environ['T']); D=T/'h1'; D.mkdir(exist_ok=True)
SEEDS=(2601,2602,2603); UP=2048; B=256; OFF=np.array([-5,-2,-1,0])
torch.set_num_threads(1)
def now():return datetime.datetime.now().astimezone().isoformat()
def read(p):return json.loads(p.read_text())
def put(p,d):
 t=p.with_suffix('.tmp'+str(os.getpid()))
 with open(t,'w') as f:
  json.dump(d,f,allow_nan=False,sort_keys=True,default=lambda a:a.tolist());f.flush();os.fsync(f.fileno())
 t.replace(p)
def atomic(p,d):
 t=p.with_suffix('.writing')
 with open(t,'wb') as f:torch.save(d,f);f.flush();os.fsync(f.fileno())
 t.replace(p)
def seal(p,d):
 if p.exists():assert read(p)==json.loads(json.dumps(d))
 else:put(p,d)
def head():
 return nn.Sequential(nn.Linear(468,128),nn.SiLU(),nn.Linear(128,96),nn.SiLU(),nn.Linear(96,6))
def decode(net,x,b):return net(((x-b['mx'])/b['sx']).clamp(-8,8).flatten(1))*b['sy']+b['my']
def score(p,y):
 e=(p-y)*np.array([1000,1000,180/np.pi,1000,1000,1000])
 v=np.c_[np.linalg.norm(e[:,:2],axis=1),abs(e[:,2]),np.linalg.norm(e[:,3:],axis=1)]
 return dict(n=len(y),signed_mean=e.mean(0),median=np.median(v,axis=0),p95=np.quantile(v,.95,axis=0),mean=v.mean(0),p95_abs=np.quantile(abs(e),.95,axis=0)) if len(y) else dict(n=0)
def data(ids):
 seen=set(); desc=[];xs=[];ys=[];ix=[];roots=[];off=0
 for i in ids:
  k='features-%02d'%i;row=rt.row(k);job=read(rt.path(k)/'job.json')
  assert row['data']==job['data']=='old' and row['outcome']=='pass' and row['id']==job['identity'] and row['code']==rt.source() and row['E0']==rt.sha(c.E0)
  names=read(rt.locked(k,'parents.json'));assert names==['view-%04d'%(512+t) for t in job['indices']]
  with np.load(rt.locked(k,'features.npz'),allow_pickle=False) as a:
   first=a['first'].astype(int);x=a['x'];y=a['y']
   assert x.shape==(len(y),155)
   inp=np.c_[x[:,:116],x[:,154]];lab=np.c_[y[:,:2],np.arctan2(y[:,2],y[:,3]),y[:,4:7]]
   assert np.isfinite(inp).all() and np.isfinite(lab).all()
   starts=np.r_[np.flatnonzero(first==np.arange(len(first))),len(first)]
   assert len(starts)==101 and len(names)==100
   for j,name in enumerate(names):
    r=read(c.OLD/'audit/views'/(name+'.json'))
    assert r['id']==name and r['draw']=='MM08-train-%06d'%int(name[5:]) and r['physical'] not in seen
    lo,hi=starts[j:j+2];assert np.all(first[lo:hi]==lo) and hi-lo==(r['paid']+4)//5
    seen.add(r['physical']);roots.append([r['draw'],r['physical'],int(hi-lo)])
   idx=np.maximum(first[:,None],np.arange(len(first))[:,None]+OFF)
   assert (first[idx]==first[:,None]).all() and (idx<=np.arange(len(first))[:,None]).all()
   ix.append(idx+off);off+=len(x);xs.append(inp);ys.append(lab)
   desc.append(dict(name=k,sha=row['files'],identity=row['id'],n=len(first)))
 return torch.from_numpy(np.vstack(xs)),torch.from_numpy(np.vstack(ys)),torch.from_numpy(np.vstack(ix)),dict(roots=roots,files=desc)
def train(seed,x,y,idx,manifest):
 torch.manual_seed(seed); net=head(); opt=torch.optim.AdamW(net.parameters(),lr=.001)
 rng=torch.Generator().manual_seed(seed);n=len(x)
 b=dict(mx=x.mean(0),sx=x.std(0).clamp_min(.0001),my=y.mean(0),sy=y.std(0).clamp_min(.002),seed=seed,manifest=manifest)
 p=D/f'{seed}.pt';u=0;losslog=[];initial=hashlib.sha256(b''.join(t.detach().numpy().tobytes() for t in net.parameters())).hexdigest()
 if p.exists():
  z=torch.load(p,map_location='cpu',weights_only=True);assert z['manifest']==manifest and z['seed']==seed
  net.load_state_dict(z['model']);opt.load_state_dict(z['opt']);rng.set_state(z['rng']);u=z['updates'];losslog=z['losslog']
 while u<UP:
  sel=torch.randint(n,(B,),generator=rng)
  pred=decode(net,x[idx[sel]],b)
  loss=(((pred-y[sel])/b['sy'])**2).mean()
  opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1,error_if_nonfinite=True);opt.step();u+=1
  if u==1 or u%128==0:
   losslog.append([u,float(loss.detach())])
   with torch.no_grad():anchor=decode(net,x[idx[:32]],b)
   digest=hashlib.sha256(b''.join(t.detach().numpy().tobytes() for t in net.parameters())).hexdigest();assert initial!=digest
   atomic(p,dict(**b,updates=u,model=net.state_dict(),opt=opt.state_dict(),rng=rng.get_state(),losslog=losslog,anchor=anchor,init=initial,final=digest))
   put(D/f'{seed}.progress.json',dict(pid=os.getpid(),at=now(),updates=u,latest=losslog[-1],n=n,seed=seed,sha=rt.sha(p)))
def reload_audit():
 x,y,idx,m=data([4]);plan=read(D/'plan.json')
 assert set(a[1] for a in m['roots']).isdisjoint(a[1] for a in plan['train']['roots'])
 assert m==plan['audit'];stats=[]
 xt,yt,it,mt=data([0]);assert mt['files']==plan['train']['files'][:1]
 for seed in SEEDS:
  p=D/f'{seed}.pt';z=torch.load(p,map_location='cpu',weights_only=True);model=head();model.load_state_dict(z['model']);model.eval()
  assert z['manifest']==rt.sha(D/'plan.json') and z['updates']==UP and rt.sha(p)==read(D/f'{seed}.progress.json')['sha']
  with torch.no_grad():
   assert torch.equal(decode(model,xt[it[:32]],z),z['anchor'])
   pred=torch.cat([decode(model,x[i],z) for i in idx.split(512)]).numpy()
  a=y.numpy();near=np.linalg.norm(a[:,:2],axis=1)<.05
  stats.append(dict(seed=seed,exact=True,sha=rt.sha(p),all=score(pred,a),near=score(pred[near],a[near]),losslog=z['losslog']))
 put(D/'audit.json',dict(pid=os.getpid(),at=now(),metrics='xy mm, abs yaw deg, handle mm; signed xyz in base axes',role='head-only E0 saw train',scores=stats))
def main():
 with open(D/'writer.lock','a') as f:
  fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
  assert os.environ['CUDA_VISIBLE_DEVICES']=='' and rt.source()=='c1d3351b59ea55b14e01d37d569c40f1f4812d3fbbcf39da977ed39015b45dcd'
  if (D/'complete.json').exists():return
  def report(state,**kw):
   d=dict(at=now(),pid=os.getpid(),state=state,ver='H1-D001',root=str(T),tmux='iros-train-01a26974',**kw);put(T/'state.json',d);print(d,flush=True)
  try:
   report('checking');x,y,ix,m=data(range(4));a,b,h,v=data([4])
   assert set(r[1] for r in m['roots']).isdisjoint(r[1] for r in v['roots'])
   plan=dict(train=m,audit=v,seeds=list(SEEDS),steps=UP,batch=B,source=rt.source(),e0=rt.sha(c.E0),script=rt.sha(__file__),offsets=OFF.tolist(),input='64 RGBD E0 features, 52 proprio, valid depth fraction only',output='station xy m, yaw rad, handle xyz m',decision=rt.sha(T/'src/D001.json'))
   seal(D/'plan.json',plan)
   for i,seed in enumerate(SEEDS):
    report('train',seed=seed,completed=i,n=len(x));train(seed,x,y,ix,rt.sha(D/'plan.json'))
   report('independent_reload',updates=UP*3,n=len(x))
   sp.run([sys.executable,'-B',__file__,'audit'],check=True)
   put(D/'complete.json',dict(at=now(),pid=os.getpid(),train=len(x),updates=UP*3,validation_head=len(a),audit=rt.sha(D/'audit.json')))
   report('head_verified',n=len(x),updates=UP*3,audit=str(D/'audit.json'))
  except BaseException:
   report('inspect',error=traceback.format_exc());raise
if __name__=='__main__':
 if sys.argv[1:]==['audit']:reload_audit()
 else:main()
