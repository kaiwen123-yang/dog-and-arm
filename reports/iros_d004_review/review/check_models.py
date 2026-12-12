"""Independent, non-dispatching D004 nominal development check. Never calls a trainer or steps physics.
Use python -B check_models.py path/to/translation_audit.py after sourcing D004 src/env.sh.
"""
import sys,os,json,hashlib
from pathlib import Path
import torch,numpy as np
from scipy.spatial.transform import Rotation
from force_run import JOBS, SRC, manifest, dataset, parents, sha, read, MODELS, reload_model, predict
import rolling_kinematics as rk

def seal(key):
 d=JOBS/key
 receipt=read(JOBS.parent/'receipts'/(key+'.json'))
 assert sha(d/'issued.json')==receipt['issued_sha'] and sha(d/'result.json')==receipt['result_sha']
 assert read(d/'issued.json')['decision']==sha(SRC/'decision.json')
 return d,receipt
def metrics(y,p,m):
 v=np.linalg.norm(p[m]-y[m],axis=1)
 if not len(v):return dict(n=0)
 return dict(n=len(v),mean=float(v.mean()),p95=float(np.percentile(v,95)),over05=int((v>.5).sum()),over1=int((v>1).sum()))
@torch.inference_mode()
def audit(ref,h):
 assert h=='0a79eb58f11368d3b593701459dd9038dac5c99251bc6458a64f2dc9b2d3d62a'
 assert torch.get_num_threads()==1 and not torch.cuda.is_initialized()
 train=manifest(parents('nominal','train'),'train')
 dev=manifest(parents('nominal','dev'),'dev')
 assert len({r['root'] for r in train+dev})==8
 assert len({r['trace']for r in train+dev})==8
 for v in train+dev:seal(v['key'])
 inputs,target,idx,meta=dataset(dev)
 scores={}; masks={}; names=[];a=[];t=[];ranges=[]
 for row in dev:
  d=JOBS/row['key']; trace=np.load(d/'trace.npz',allow_pickle=False)
  s=trace['sensor'].astype(float);g=trace['signals'];q=trace['qpos'];v=trace['qvel']
  sw=row['sw'];k=np.arange(16,len(s));names.extend([row['task']]*len(k))
  f=g[:10*(len(s)-1)].reshape(-1,10,26)
  axes=Rotation.from_quat(q[k-1][:,[4,5,6,3]]).inv()
  t.append(axes.apply(f[k-1,:,14:17].mean(1)))
  est=rk.candidates(s,sw,ref)
  a.append({m:val[k-1] for m,val in est.items() if m in ('analytic','blend35','mean3','mean5')})
  active=np.linalg.norm(v[k,:2],axis=1)
  f8=f[k[:,None]-np.arange(1,9)]
  free=(np.isin(f8[:,:,:,0],[0,1])&(f8[:,:,:,1]<1e-7)).all(axis=(1,2))&(k<sw)
  on=np.isin(f8[:,:,:,0],[4,5]).all(axis=(1,2))&(k>=sw+8)
  for tag,b in dict(moving=free&(active>.05),stopped=free&(active<.005),loaded=on,all=k>0).items():masks.setdefault(tag,[]).append(b)
 masks={k:np.concatenate(v)for k,v in masks.items()}
 y=np.vstack(t)
 assert np.allclose(y,target.numpy(),atol=2e-6)
 for k,v in masks.items():assert np.array_equal(v,np.concatenate([m[k] for _,m in meta]))
 est={m:np.vstack([b[m] for b in a]) for m in a[0]}
 check=[];nupdate=0
 for seed in (4101,4102,4103):
  folder,receipt=seal('force-nominal-train-'+str(seed))
  plan=read(folder/'force_plan.json')
  assert plan['parents']==train and plan['seed']==seed
  for n,f in plan['source'].items():assert sha(SRC/n)==f
  rv=read(folder/'reload.json')
  trained=read(folder/'trained.json')
  assert len(rv['verified'])==len(trained)==len(MODELS)==7
  for m,v in trained.items():
   ck=folder/(m+'.pt')
   old=rv['verified'][m]
   assert old['exact'] and rv['pid']!=old['writer'] and old['verified_steps']==512 and old['sha']==v['sha']
   net,z=reload_model(ck,m,v['sha'],sha(folder/'force_plan.json'))
   assert z['initial']!=z['final'] and z['updates']==512 and z['writer_pid']!=os.getpid()
   pred=predict(net,inputs,idx,z).numpy();assert np.isfinite(pred).all()
   est[m+'_'+str(seed)]=pred
   check.append(dict(model=m,seed=seed,sha=v['sha'],updates=z['updates'],writer=z['writer_pid'],verifier=rv['pid']))
   nupdate+=z['updates']
  assert receipt['training_updates']==3584
 names=np.asarray(names)
 for method,x in est.items():
  scores[method]={s:metrics(y,x,mask) for s,mask in masks.items()}
  for task in sorted(set(names)):
   for seg in ('moving','loaded'):
    scores[method][seg+'_'+task]=metrics(y,x,masks[seg]&(names==task))
 summary={m:{seg:{'mean_over_seeds':float(np.mean([scores[m+'_'+str(k)][seg]['mean'] for k in (4101,4102,4103)])),'seed_values':[scores[m+'_'+str(k)][seg]['mean'] for k in (4101,4102,4103)]}for seg in masks}for m in MODELS}
 print(json.dumps(dict(physics=0,additional_training=0,verified_updates=nupdate,checks=check,train_roots=[v['root']for v in train],dev_roots=[v['root']for v in dev],sources=plan['source'],estimator_sha=h,scores=scores,summary=summary),allow_nan=False))
if __name__=='__main__':audit(rk.ref_context(sys.argv[1]),sha(Path(rk.__file__)))
