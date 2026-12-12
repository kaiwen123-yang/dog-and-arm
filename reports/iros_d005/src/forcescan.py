"""Frozen commissioning data. Only historical substeps. No evaluation input used to command motion."""
from pathlib import Path
import sys,json,os
from stage import read,put,V,rt,np
from sense import Sense
from scipy.spatial.transform import Rotation
from effort_proxy import tcp_jacobian
R=Path(os.environ['R']);dest=Path(sys.argv[2])
panel=read(R/'src/panel.json')['K']
table={}
for i,k in enumerate(panel):
 path=V/k['origin']/k['key'];r=read(path/'result.json')
 assert rt.sha(path/'trace.npz')==k['trace']==r['trace']
 a=np.load(path/'trace.npz');s,c,f=a['sensor'],a['control'],a['signals']
 j=r['sw'];end=min(j+400,len(c))
 p,u=s[:end,:52],s[:end,52:75]
 x=Sense('body5',seed='mean').batch(p,u,np.arange(end)>j)
 records=[]
 for t in [-5,0,10,20,30,40,45,50,55,60,70,80,100,125,150,200,250,300,340,380]:
  h=j+t
  if h>=end:continue
  b=f[h*10]
  # Used for interpretation of the measured force, not a controller.
  m=Rotation.from_quat(np.roll(a['qpos'][h,3:7],-1)).as_matrix()
  ang=np.arctan2(.724,-.095)+np.deg2rad(b[3])
  unit=np.array([-np.sin(ang),np.cos(ang),0])
  records.append([t,float((-m@x[h])@unit),float(np.linalg.norm(x[h])),float(b[1]),float(1e3*b[8]),float(1e3*b[9]),float(1e3*b[10]),float(b[11]),float(b[12])])
 table[str(i)]=dict(task=k['task'],trace=k['trace'],load=k['load'],ticks=records)
put(dest/'result.json',dict(physics_steps=0,training_updates=0,history=table,fields=['offset','F_observed_t','F_est_norm','F_true_norm','t_mm','r_mm','z_mm','finger1','finger2'],deployment=False))
