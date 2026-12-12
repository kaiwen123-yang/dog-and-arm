"""OSMesa depth sample calibration on MM09 clean train only. Static renders, no dynamics or test scenes."""
from native2 import *
import depth_pose as dp
from scipy.spatial.transform import Rotation
Q=T/'phase_fit'
def phase(x,y):
 dp._RAYS=np.stack(((dp._U-63.5+x)/dp._F,(dp._V-63.5+y)/dp._F,np.ones_like(dp._V)),axis=-1)
def points(i):
 key=f'clean-{i:04}';r=c.result(key);s=c.draws('train')[i];assert r['draw']==s['id'] and r['split']=='train'
 with np.load(c.locked(key,'motion.npz')) as a:q=a['qpos'];v=a['qvel']
 w=n.World(rt.OLD9,s);sensor=w.writer.sensors;algo=dp.DepthPose(s['side'])
 try:
  for t in [130,170,210,265,320,370,420,470]:
   if t>=len(q):continue
   p=sensor.proprio(q[t],v[t]);_,z,m=sensor.image(q[t],v[t])
   B=Rotation.from_quat(np.roll(q[t,3:7],-1)).as_matrix()
   yaw=w.j.yaw-np.arctan2(B[1,0],B[0,0])
   xy=(B.T@np.r_[w.j.station-q[t,:2],0.])[:2]
   h=B.T@(sensor.scratch.site_xpos[w.j.handle]-q[t,:3])
   assert abs(q[t,w.j.hinge.qposadr.item()])<.0001
   yield (algo,p,z,m,np.r_[xy,np.arctan2(np.sin(yaw),np.cos(yaw)),h],i,t)
  assert not w.j.steps
 finally:w.close()
def eval_phase(pts,x,y):
 phase(x,y);scores=[];errors=[]
 for algo,p,z,m,target,i,t in pts:
  pred=algo.estimate(p,z,m)
  if pred is None:scores.append(15.);continue
  err=(pred-target)*np.array([1000,1000,180/np.pi,1000,1000,1000])
  v=np.r_[np.linalg.norm(err[:2]),abs(err[2]),np.linalg.norm(err[3:])]
  errors.append(v);scores.append(float(np.clip(v[0]+10*v[1]+v[2],0,15)))
 return dict(dx=x,dy=y,n=len(pts),valid=len(errors),objective=float(np.mean(scores)),p95=np.quantile(errors,.95,axis=0).tolist() if errors else None)
if __name__=='__main__':
 Q.mkdir(exist_ok=True)
 with open(Q/'writer.lock','a') as f:
  fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
  spec=dict(code=rt.sha(__file__),pose=rt.sha(dp.__file__),fit=[0,1,2,3],check=[4,5,6,7],source=[rt.sha(c.locked(f'clean-{i:04}','motion.npz')) for i in range(8)],grid=[-.375,-.125,0,.125,.375],objective='xy mm+10*yaw deg+handle mm, clamp to 15, missing fixed 15',steps=0)
  seal(Q/'plan.json',spec)
  if (Q/'report.json').exists():sys.exit(0)
  pts=[r for i in spec['fit'] for r in points(i)]
  grid=[eval_phase(pts,x,y) for x in spec['grid'] for y in spec['grid']]
  best=min(grid,key=lambda r:r['objective']);seal(Q/'fit.json',dict(best=best,grid=grid))
  pts=[r for i in spec['check'] for r in points(i)]
  audit=eval_phase(pts,best['dx'],best['dy'])
  report=dict(best=best,check=audit,default=eval_phase(pts,-.125,.375),steps=0,at=now(),eligible=bool(audit['valid']>=16 and audit['p95'][0]<1.5 and audit['p95'][1]<.1 and audit['p95'][2]<2.))
  put(Q/'report.json',report);print(report)
