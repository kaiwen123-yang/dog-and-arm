"""Static kinematics at measured qpos/qvel. No integration or commands.
Project the two contact points into tool axes. 50 Hz body logs, never a substitute for the 500 Hz verdict.
"""
import hashlib,json,os
import mujoco as mj
import numpy as np
from pathlib import Path
V=Path(os.environ['V']);R=Path(os.environ['R'])
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def model(s):return mj.MjModel.from_binary_path('/root/autodl-tmp/mm09-20261210/B/native-models/'+s+'.mjb')
models={k:model(k) for k in ('pull','push')}
def inspect(path):
 r=read(path/'result.json')
 assert sha(path/'trace.npz')==r['trace']
 side=r['task'][:-2];m=models[side];d=mj.MjData(m)
 with np.load(path/'trace.npz',allow_pickle=False)as f:
  q=f['qpos'];v=f['qvel'];s=f['signals']
 idx=np.flatnonzero(np.isin(s[::10,0],[4,5]))
 rod=m.geom('door_single_'+('front'if side=='pull'else 'back')+'_handle_grip').id
 site=m.site('door_single_'+('front'if side=='pull'else 'back')+'_handle').id
 tcp=m.site('p4_grasp').id
 finger=[m.geom('piper_gripper_link%d_collision_0'%i).id for i in (1,2)]
 J=np.zeros((3,m.nv))
 data=[];multiple=0;missing=0
 for i in idx:
  d.qpos[:]=q[i];d.qvel[:]=v[i]
  mj.mj_fwdPosition(m,d)
  rot=d.site_xmat[tcp].reshape(3,3)
  e=d.site_xpos[tcp]-d.site_xpos[site];etool=e@rot
  er=d.site_xpos[site]-d.xanchor[-1];er[2]=0;er/=np.linalg.norm(er)
  tan=np.cross([0.,0.,1.],er)
  z=s[i*10]; assert abs(e@tan-z[8])<2e-6 and abs(np.linalg.norm(e)-z[2])<2e-6
  speeds=[[],[]]
  for c in d.contact:
   if rod not in c.geom:continue
   fid=next(g for g in c.geom if g!=rod)
   if fid not in finger:continue
   mj.mj_jac(m,d,J,None,c.pos,m.geom_bodyid[rod])
   vr=J@d.qvel
   mj.mj_jac(m,d,J,None,c.pos,m.geom_bodyid[fid])
   vf=J@d.qvel
   nv=c.frame[:3]
   rel=vf-vr
   tangential=rel-nv*(nv@rel)
   speeds[finger.index(fid)].append(float((tangential@rot)[2]*1e3))
  if any(len(b)>1 for b in speeds):multiple+=1
  if any(not b for b in speeds):missing+=1
  u=[np.mean(b)if b else np.nan for b in speeds]
  data.append([i,z[3],*etool*1e3,*(tan@rot),*(z[14:17]@rot),*z[11:13],*u,z[1],z[2]*1e3,z[8]*1e3,z[9]*1e3])
 if not data:return {}
 a=np.asarray(data)
 def group(mask):
  y=a[mask]
  if len(y)<2:return None
  return dict(n=len(y),z0_mm=float(y[0,4]),zend_mm=float(y[-1,4]),pad_slip_integral_mm=[float(.02*np.nansum(y[:-1,i])) for i in (13,14)],median_slip_mm_s=[float(np.nanmedian(y[:,i]))for i in (13,14)],projection_normal_abs=float(np.median(abs(y[:,6]))),projection_tool_axis_abs=float(np.median(abs(y[:,7]))),median_tool_force_z_N=float(np.median(y[:,10])),mean_normal_force_N=y[:,11:13].mean(0).tolist())
 return dict(panel=path.parent.name,key=path.name,root=r['root'],task=r['task'],full=r['full'],events=r['events'],trace=r['trace'],missing=missing,multiple=multiple,
  all=group(np.ones(len(a),dtype=bool)),first=group((a[:,0]>=r['sw']+15)&(a[:,0]<r['sw']+40)),later=group((a[:,0]>=r['sw']+75)&(a[:,0]<r['sw']+125)),tail=group(a[:,0]>=a[-1,0]-24),
  peak_N=float(s[np.isin(s[:,0],[4,5]),1].max()),samples=a[::10].tolist())
cases=[p for d in (V/'reg1',V/'newpanel')for p in sorted(d.glob('dev-*_K'))]
cases+=sorted((R/'jobs').glob('domain-train-pull15-00-mix_*_reference'))
assert len(cases)==27
out=[inspect(p)for p in cases]
print(json.dumps(dict(columns=['tick','door_deg','tool_x_mm','tool_y_mm','tool_z_mm','t_dot_tool_x','t_dot_tool_y','t_dot_tool_z','reaction_x','reaction_y','reaction_z','pad1_N','pad2_N','pad1_slip_z_mm_s','pad2_slip_z_mm_s','force_N','tcp_mm','tan_mm','rad_mm'],rows=out),allow_nan=False))
