"""Kinematic feasibility around one archived station. Uses no control, simulation time or actors."""
import numpy as np,mujoco as mj,os,json
from pathlib import Path
from p4_fixed_door import IK
from scipy.spatial.transform import Rotation
V=Path(os.environ['V'])
m=mj.MjModel.from_binary_path('/root/autodl-tmp/mm09-20261210/B/native-models/pull.mjb')
d=mj.MjData(m);ik=IK(m);p=V/'reg1/dev-001_lo_K'
a=json.loads((p/'result.json').read_bytes())
with np.load(p/'trace.npz') as z:q=z['qpos'][a['sw']].copy()
def rz(deg):return Rotation.from_euler('z',deg,degrees=True).as_matrix()
def inspect(y0,rate,dyaw=0,dz=0,dx=0,pitch=0):
 x=q.copy();x[-1]=0.;x[-3],x[-2]=.011,-.011
 ori=Rotation.from_quat(np.roll(x[3:7],-1)).as_matrix()
 x[:3]+=ori@np.array([dx*.001,0.,dz*.001])
 x[3:7]=np.roll(Rotation.from_matrix(rz(dyaw)@ori@Rotation.from_euler('y',pitch,degrees=True).as_matrix()).as_quat(),1)
 ik.d.qpos[:]=x
 rot=np.array([[0.,0.,1.],[0.,1.,0.],[-1.,0.,0.]])
 seed=x[ik.q].copy();records=[]
 for angle,yaw in [(0,float(v)) for v in np.linspace(0,y0,max(2,int(abs(y0)/2)+1))]+[(float(g),y0+rate*g) for g in np.arange(.5,25.1,.5)]:
  ik.d.qpos[-1]=np.deg2rad(angle);mj.mj_kinematics(m,ik.d)
  pos=ik.d.site_xpos[7].copy();seed,pe,ae=ik.solve(pos,rz(yaw)@rot,seed,iterations=24)
  v=ik.d;mar=np.minimum(seed-ik.bounds[:,0],ik.bounds[:,1]-seed)
  mj.mj_fwdPosition(m,v)
  # Only contacts that involve an arm, excluding handle bar versus two finger bodies
  contacts=[]
  for c in v.contact:
   j,k=sorted([int(c.geom1),int(c.geom2)])
   if not (61<=j<=87 or 61<=k<=87):continue
   if j in (85,87) and k==91:continue
   contacts.append([j,k])
  records.append((angle,yaw,pe*1000,np.rad2deg(ae),np.min(mar),int(np.argmin(mar))+1,contacts))
  if pe>.002 or ae>.03 or contacts:break
 return dict(yaw0=y0,rate=rate,leg_dz=dz,body_yaw=dyaw,dx=dx,pitch=pitch,last=records[-1],min_margin=float(min(t[4]for t in records)),max_pe=max(t[2]for t in records),ok=(records[-1][0]==25 and not contacts and pe<=.002 and ae<=.03))
L=[inspect(t,r)for t in range(-65,71,5)for r in (-1/6,.4,1.)]
print(json.dumps(L))
