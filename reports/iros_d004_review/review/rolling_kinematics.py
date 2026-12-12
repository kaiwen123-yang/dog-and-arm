"""Read-only pre-existing D002/D003 logs. No new commands or integration.
Run in original D003 environment. Provide path to review/translation_audit.py as argv[1].
"""
import hashlib,json,sys,os
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
# Only import the previous analytic functions, not the old top-level report.
def ref_context(path):
 import ast
 code=ast.parse(Path(path).read_text(encoding='utf8'))
 scope={}
 keep=[n for n in code.body if isinstance(n,(ast.Import,ast.ImportFrom,ast.FunctionDef))]
 exec(compile(ast.Module(body=keep,type_ignores=[]),'analytic_reference','exec'),scope)
 scope['coef']=scope['coefs']()
 return scope

def centers(p):
 a,h,k=p[:,:12].reshape(len(p),4,3).transpose(2,0,1)
 r,l=np.array([1.,1,-1,-1]),np.array([-1.,1,-1,1])
 x=r*.3285-.26*np.sin(h)-.28*np.sin(h+k)
 y=l*(.045+.0522+.0088+.04379)
 z=-.26*np.cos(h)-.28*np.cos(h+k)
 return np.stack((x,l*.065+np.cos(a)*y-np.sin(a)*z,np.sin(a)*y+np.cos(a)*z),-1)
def velocity(p):
 a,h,k=p[:,:12].reshape(len(p),4,3).transpose(2,0,1)
 da,dh,dk=p[:,23:35].reshape(len(p),4,3).transpose(2,0,1)
 dp=p.copy();dm=p.copy()
 dp[:,:12]+=1e-5*p[:,23:35];dm[:,:12]-=1e-5*p[:,23:35]
 c=centers(p);dc=(centers(dp)-centers(dm))/2e-5
 spin=dh+dk+p[:,35:39]
 w=p[:,None,49:52];up=-p[:,None,46:49];up/=np.linalg.norm(up,axis=-1,keepdims=True)
 full=w+np.stack((da,spin*np.cos(a),spin*np.sin(a)),-1)
 return -dc-np.cross(w,c)+np.cross(full,up*.096)
def acc(v,p):
 return 50.*np.diff(v,axis=0)+np.cross((p[1:,49:52]+p[:-1,49:52])*.5,(v[1:]+v[:-1])*.5)
def candidates(s,sw,ref):
 old,fit=ref['base'](s,sw)
 p=s[:,:52].copy()
 v=velocity(p)
 a=acc(v.mean(axis=1),p)
 out=dict(analytic=old['base'],wheel=old['encoder_x'],rolling=fit(a),
          rolling_median=fit(acc(np.median(v,axis=1),p)),
          rolling_yz=fit(a*np.array([0.,1.,1.])),
          rolling_z=fit(a*np.array([0.,0.,1.])))
 for n in (3,5,8):
  t=np.vstack([np.zeros(3),a.cumsum(0)])
  j=np.arange(1,len(t));k=np.maximum(0,j-n)
  out['mean'+str(n)]=fit((t[j]-t[k])/(j-k)[:,None])
 # Pre-decision estimate only. No phase, judge velocity or labels in the switch.
 eff=np.linalg.norm(v.mean(axis=1)[:,:2],axis=1)[1:]
 out['switch35']=np.where((eff>.05)[:,None],out['mean3'],out['mean5'])
 blend=np.clip((eff-.02)/.06,0.,1.)[:,None]
 out['blend35']=out['mean5']+blend*(out['mean3']-out['mean5'])
 return out

def measure(d,ref):
 r=json.loads((d/'result.json').read_bytes());fn=d/'trace.npz'
 assert hashlib.sha256(fn.read_bytes()).hexdigest()==r['trace']
 with np.load(fn,allow_pickle=False) as f:
  s=f['sensor'].astype(float);q=f['qpos'];v=f['qvel'];g=f['signals'];u=f['applied']
 assert np.array_equal(s[1:,68:75],u[:-1,2:])
 n=len(s);idx=np.arange(1,n);sw=r['sw']
 preds=candidates(s,sw,ref)
 for t in (175,sw+45):
  h=candidates(s[:t],sw,ref)
  for name,x in h.items():assert np.allclose(x,preds[name][:t-1],atol=1e-7,rtol=1e-8)
 f=g[:(n-1)*10].reshape(-1,10,26)
 R=Rotation.from_quat(np.roll(q[:-2,3:7],-1,axis=1)).as_matrix().transpose(0,2,1)
 truth=(R@f[:,:,14:17].mean(1)[...,None])[...,0]
 def past8(x):return np.convolve(x.astype(int),np.ones(8),'full')[:len(x)]==8
 groups={'loaded':past8(np.isin(f[:,:,0],[4,5]).all(1))&(idx>=sw+8)}
 if d.name.endswith(('_lo_K','_clean_recover')):
  free=past8((np.isin(f[:,:,0],[0,1])&(f[:,:,1]<1.e-7)).all(1))&(idx<sw)
  sp=np.linalg.norm(v[idx,:2],axis=1)
  groups.update(moving=free&(sp>.05),slow=free&(sp<.005))
 meta=dict(group=d.parent.name,job=d.name,root=r['root'],task=r['task'],load=r['job']['load'],trace=r['trace'])
 return meta,{name:{k:np.linalg.norm(z[m]-truth[m],axis=1) for k,z in preds.items()} for name,m in groups.items()}
def stats(v):
 return dict(n=len(v),mean=float(np.mean(v)),p95=float(np.quantile(v,.95)),max=float(np.max(v)),over05=int((v>.5).sum()),over1=int((v>1).sum()))
def report(ref):
 V,W=map(lambda k:Path(os.environ[k]),('V','W'))
 cases=[measure(d,ref) for b in (V/'reg1',V/'newpanel',W/'recovery') for d in sorted(b.glob('dev-*')) if d.name.endswith(('_K','_recover'))]
 assert len(cases)==48
 def group(g,cond=lambda m:True):
  q=[s[g]for m,s in cases if g in s and cond(m)]
  return {k:dict(**stats(np.concatenate([v[k] for v in q])),better=int(sum(v[k].mean()<v['analytic'].mean() for v in q)),traces=len(q))for k in q[0]}
 result={g:group(g)for g in ('moving','slow','loaded')}
 result['high_pull']=group('loaded',lambda m:m['load']=='hi' and m['task'].startswith('pull'))
 for g in ('moving','slow','loaded'):
  for name,cond in [('D002',lambda m:m['group']!='recovery'),('D003',lambda m:m['group']=='recovery')]:
   result[name+'_'+g]=group(g,cond)
 assert result['moving']['analytic']['over05']==146 and abs(result['loaded']['analytic']['mean']-.1518456576)<1e-6
 result['by_case']=[dict(**m,statistics={g:{k:stats(a)for k,a in f.items()}for g,f in s.items()}) for m,s in cases]
 print(json.dumps(result,allow_nan=False))
if __name__=='__main__':report(ref_context(sys.argv[1]))
