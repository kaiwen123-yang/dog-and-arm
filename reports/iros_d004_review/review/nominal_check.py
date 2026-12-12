"""Offline D004 development roots, fixed comparator. Input directories must have sealed results.
Under the frozen stage_env.sh, run python -B nominal_check.py PATH_TO_TRANSLATION_AUDIT.py .
"""
from pathlib import Path
import json,hashlib,sys
import numpy as np
import rolling_kinematics as rk
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def obj(p):return json.loads(p.read_bytes())
def evaluate(ref,source_hash):
 assert source_hash=='0a79eb58f11368d3b593701459dd9038dac5c99251bc6458a64f2dc9b2d3d62a'
 R=Path('/root/autodl-tmp/iros-d004-20261212')
 rows=[];roots=set();grouped={}
 for task in ('pull15','pull25','push15','push25'):
  for split in ('train','dev'):
   key='domain-'+split+'-'+task+'-00-nominal'
   receipt=R/'receipts'/(key+'.json')
   if not receipt.exists():continue
   d=R/'jobs'/key
   seal=obj(receipt);r=obj(d/'result.json')
   assert sha(d/'result.json')==seal['result_sha'] and sha(d/'issued.json')==seal['issued_sha']
   assert sha(d/'domain_plan.json')==r['plan'] and r['trace']==sha(d/'trace.npz')
   assert r['split']==split and r['task']==task and r['root'] not in roots
   roots.add(r['root'])
   assert not r['oracle'] and r['hidden_invariance']==r['decisions']
   rec=dict(key=key,split=split,root=r['root'],trace=r['trace'],task=task,full=r['full'],E=r['events'],early=(r.get('entry') or {}).get('early'),cause=r.get('failure'),steps=r['steps'])
   with np.load(d/'trace.npz',allow_pickle=False) as z:
    s=z['sensor'].astype(float);q=z['qpos'];v=z['qvel'];u=z['applied'];g=z['signals']
   assert np.array_equal(s[1:,68:75],u[:-1,2:])
   n=len(s);idx=np.arange(1,n);sw=r['sw'] if r['sw'] is not None else n
   f=g[:10*(n-1)].reshape(-1,10,26)
   def past8(x):return np.convolve(x.astype(int),np.ones(8),'full')[:len(x)]==8
   load=past8(np.isin(f[:,:,0],[4,5]).all(1))&(idx>=sw+8)
   active=np.linalg.norm(v[idx,:2],axis=1)>.05
   requested=(np.abs(u[idx-1,:2]).max(1)>1e-7)
   rec.update(loaded=int(load.sum()),loaded_motion=int((active&load).sum()),loaded_requested=int((requested&load).sum()),loaded_motion_requested=int((requested&load&active).sum()))
   if split=='dev':
    pred=rk.candidates(s,sw,ref)
    for t in (175,min(sw+45,n)):
     short=rk.candidates(s[:t],sw,ref)
     for name,vv in pred.items():assert np.allclose(short[name],vv[:t-1],atol=1e-7,rtol=1e-8)
    b=rk.Rotation.from_quat(np.roll(q[:-2,3:7],-1,axis=1)).as_matrix().transpose(0,2,1)
    truth=(b@f[:,:,14:17].mean(1)[...,None])[...,0]
    free=past8((np.isin(f[:,:,0],[0,1])&(f[:,:,1]<1e-7)).all(1))&(idx<sw)
    rec['groups']={}
    for label,mask in [('moving',free&active),('slow',free&(np.linalg.norm(v[idx,:2],axis=1)<.005)),('loaded',load)]:
     rec['groups'][label]={}
     if not mask.any():continue
     for method in ('analytic','wheel','rolling','mean3','mean5','blend35'):
      e=np.linalg.norm(pred[method][mask]-truth[mask],axis=1)
      rec['groups'][label][method]=rk.stats(e)
      grouped.setdefault(label,{}).setdefault(method,[]).append(e)
    rec['peak_loaded_N']=float(g[np.isin(g[:,0],[4,5]),1].max()) if load.any() else None
   rows.append(rec)
 groups={a:{method:dict(**rk.stats(np.concatenate(ee)),roots=len(ee),root_mean=float(np.mean([w.mean() for w in ee])))for method,ee in pairs.items()}for a,pairs in grouped.items()}
 print(json.dumps(dict(complete=len(roots)==8,root_count=len(roots),estimator_sha=source_hash,rows=rows,dev_only=groups),allow_nan=False))
if __name__=='__main__':evaluate(rk.ref_context(sys.argv[1]),sha(Path(rk.__file__)))
