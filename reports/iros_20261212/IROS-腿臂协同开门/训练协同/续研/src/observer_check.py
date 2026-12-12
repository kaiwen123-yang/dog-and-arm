"""Offline check of the dynamic external-effort proxy against D002 actual force vectors.
Per-episode estimates only access current/past measured channels and servo interpolation flags.
"""
from compare import *
from effort_dynamic import integrated
from scipy.spatial.transform import Rotation
def evaluate(path):
 r=read(path/'result.json');assert sha(path/'trace.npz')==r['trace']
 with np.load(path/'trace.npz') as a:
  obs=a['sensor'].astype(float);q=a['qpos'];u=a['applied'];logs=a['control'];f=a['signals']
  assert same(obs[1:,68:75],u[:-1,2:])
  ctr=np.arange(1,len(obs))
  interp=ctr>r['sw'] if r['sw'] is not None else np.zeros(len(ctr),bool)
  p0,p=obs[:-1],obs[1:]
  _,est,mis=integrated(p0[:,16:22],p0[:,39:45],p0[:,49:52],p[:,16:22],p[:,39:45],p[:,49:52],p0[:,68:74],p[:,68:74],interp)
  # After estimating all forces, transform the logged external force to body axes for evaluation only.
  R=Rotation.from_quat(np.roll(q[:-2,3:7],-1,axis=1)).as_matrix()
  # p6_contacts.ContactMeter already gives the force ON the robot (line 148).
  reaction=(R.transpose(0,2,1)@f[:len(ctr)*10,14:17].reshape(-1,10,3).mean(1)[...,None])[...,0]
  phase=f[:len(ctr)*10:10,0]
  diff=est-reaction;er=abs(np.linalg.norm(est,axis=1)-np.linalg.norm(reaction,axis=1))
  cosine=np.sum(reaction*est,axis=1)/(1.e-9+np.linalg.norm(est,axis=1)*np.linalg.norm(reaction,axis=1))
  slices={}
  for key,mask in [('reach',phase==2),('open_hold',np.isin(phase,[4,5])),('release',phase==6)]:
   idx=mask&(np.linalg.norm(reaction,axis=1)>.5)
   slices[key]=dict(n=int(mask.sum()),magnitude_p95_N=float(np.quantile(er[mask],.95)) if mask.any() else None,vector_p95_N=float(np.quantile(np.linalg.norm(diff[mask],axis=1),.95)) if mask.any() else None,direction_n=int(idx.sum()),median_cosine=float(np.median(cosine[idx])) if idx.any() else None)
  return dict(key=r['key'],task=r['task'],load=r['job']['load'],intervals=len(ctr),slices=slices)
if __name__=='__main__':
 import sys
 names=sys.argv[1:];out={}
 for name in names:
  out[name]=[evaluate(p.parent) for p in sorted((V/name).glob('*/result.json'))]
  for lev in ['lo','mid','hi']:
   rows=[z['slices']['open_hold'] for z in out[name] if z['load']==lev and z['slices']['open_hold']['n']]
   print(name,lev,[(round(r['magnitude_p95_N'],3),round(r['vector_p95_N'],3),round(r['median_cosine'],3) if r['direction_n'] else None) for r in rows])
 pack(V/'audits'/'observer_robot_frame.json',dict(physics=0,used_in_controller=False,first_moment='previous completed 20ms',data=out))
