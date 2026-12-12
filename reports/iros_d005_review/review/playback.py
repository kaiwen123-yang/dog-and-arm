"""Extract numeric readback for aligned videos. Use only original results and trace data."""
import json,os,hashlib
from pathlib import Path
import numpy as np
F,R,V=[Path(os.environ[k]) for k in ('F','R','V')]
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def extract(movie):
 d=F/'jobs'/movie
 v=read(d/'result.json');m=v['metadata']
 assert read(F/'receipts'/(movie+'.json'))['result_sha']==sha(d/'result.json')
 name,sub=m['pair'].split(':')
 r=read(F/'jobs'/name/'result.json')
 source=r['source']
 left=F/'jobs'/name/'K'
 if name=='pushreplay19':left=F/'jobs'/'phase19_hi'/'K'
 if not left.exists():
  info=read(R/'src/panel.json')['K'][source]
  left=V/info['origin']/info['key']
 right=F/'jobs'/name/sub
 def get(path,k):
  p=read(path/'result.json')
  assert sha(path/'trace.npz')==p['trace']==m[k]['trace']and p['root']==r['meta']['root']
  assert p['steps']==m[k]['steps']and p['events']==m[k]['events']
  with np.load(path/'trace.npz',allow_pickle=False)as z:
   sig=z['signals'];clocks=np.r_[np.arange(0,len(sig),20),len(sig)];idx=np.maximum(0,clocks-1)
   log=sig[idx];states=z['qpos'][np.minimum(idx//10,len(z['qpos'])-1)];u=z['applied'][idx//10]
   ref=np.zeros((len(log),2));ft=np.zeros(len(log));active=np.zeros(len(log))
   if k=='right':
    ref=z['low'][idx//10,:2]
    ft=z['aux'][idx//10,4];active=z['aux'][idx//10,17]
    assert p['origin']==0 and p['from_zero'] and p['full']
   mask=np.isin(sig[:,0],[4,5])
   a=np.c_[log[:,3],log[:,1],1000*log[:,2],log[:,0],1000*u[:,:2],1000*ref,ft,active]
   return dict(data=a.round(5).tolist(),steps=len(sig),end=len(sig)*.002,events=[i['end_step']*.002 for i in p['event_log']],max_tcp_mm=1000*sig[mask,2].max(),max_force=sig[mask,1].max(),trace=p['trace'])
 return dict(name=movie,sha=v['sha256'],pair=m['pair'],fps=m['fps'],n=m['frames'],left=get(left,'left'),right=get(right,'right'),early=m['right']['early_ms'])
print(json.dumps([extract(k) for k in ('xfilm','movie08','movie05','teamfilm','highfilm','pushfilm')],allow_nan=False))
