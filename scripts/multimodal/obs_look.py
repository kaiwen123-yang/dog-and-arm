"""Finite multijoint gaze postures and continuous high-level teacher references."""
import argparse
from functools import lru_cache
import json
from pathlib import Path
import numpy as np
import mujoco as mj
from scipy.optimize import least_squares
from learning.b0.physics import ActionMap,build
from learning.multimodal.sensors import RobotSensors,DEPTH_RANGE_M
from scripts.b0.eval_contact_segments import continuous_initial
from scripts.multimodal.collect_feasibility import teacher_config
from scripts.multimodal.mm02_physics import scenes
from scripts.multimodal.mm03_plant import verified_file
from scripts.multimodal.mm05_common import read,write

class WristSensors(RobotSensors):
    def __init__(self,model,handle_site,panel_rgb=None,size=128):
        super().__init__(model,handle_site,panel_rgb)
        if size not in (64,128,256):raise ValueError(size)
        self.size=int(size)
    def image(self,qpos,qvel):
        d=self.scratch;d.qpos[:]=qpos;d.qvel[:]=qvel;mj.mj_forward(self.model,d)
        if self.renderer is None:self.renderer=mj.Renderer(self.model,height=self.size,width=self.size)
        r=self.renderer;r.update_scene(d,camera="wrist_rgbd",scene_option=self.option)
        r.disable_depth_rendering();rgb=r.render().copy()
        r.enable_depth_rendering();depth=r.render().copy();r.disable_depth_rendering()
        valid=np.isfinite(depth)&(depth>=DEPTH_RANGE_M[0])&(depth<=DEPTH_RANGE_M[1]);depth[~valid]=0
        return rgb,depth,valid

def project_points(model,data,points,size):
    cam=model.camera("wrist_rgbd").id
    v=(points-data.cam_xpos[cam])@data.cam_xmat[cam].reshape(3,3);z=-v[:,2]
    f=size*.5/np.tan(np.deg2rad(model.cam_fovy[cam])/2)
    pix=np.column_stack(((size-1)*.5+f*v[:,0]/np.maximum(z,.001),(size-1)*.5-f*v[:,1]/np.maximum(z,.001)))
    return pix,z
def grip_points(model,d,side,site):
    grip=model.geom("door_single_"+("front" if side=="pull" else "back")+"_handle_grip").id
    axis=d.geom_xmat[grip].reshape(3,3)[:,2]
    return np.array([d.site_xpos[site],*(d.geom_xpos[grip]+scale*model.geom_size[grip,1]*axis for scale in (-.85,-.4,0.,.4,.85))])
def coverage(model,d,side,site,depth,valid):
    n=len(depth);xy,z=project_points(model,d,grip_points(model,d,side,site),n);passed=[]
    for (u,v),dist in zip(xy,z):
        x,y=np.rint((u,v)).astype(int);radius=max(1,n//64)
        sel=np.s_[max(0,y-radius):min(n,y+radius+1),max(0,x-radius):min(n,x+radius+1)]
        passed.append(bool(dist>.05 and 0<=x<n and 0<=y<n and np.any(valid[sel]&(np.abs(depth[sel]-dist)<.035))))
    return dict(center_visible=passed[0],partial_grip_visible=any(passed[1:]),verified_sample_count=sum(passed[1:]),
                center_uv=xy[0],depth_valid_fraction=float(valid.mean()))
def smooth(x):
    x=np.clip(x,0.,1.);return x*x*(3.-2.*x)
@lru_cache(maxsize=2)
def registry(root):return read(Path(root)/"A/kinematic.json")
def teacher_high(world,expert9):
    cmd=np.asarray(expert9,dtype=float).copy()
    selected=world.job.get("look")
    if selected=="oldpulse":
        v=int(world.job["draw_index"])%4
        tick=world.tick;u=(tick-(0,8,17,29)[v])/(70,95,110,140)[v]
        if 0<u<1. and world.j.i==0:
            cmd[6]=np.clip(cmd[6]+(.55,1.,.75,1.)[v]*.2*np.sin(np.pi*u)**2/world.writer.mapping.scale[20],-1.,1.)
        return cmd
    if selected not in ("look0","look1"):return cmd
    side=world.job["side"];candidate=registry(str(world.root))["selected"][side][selected]
    mapping=world.writer.mapping
    arm_bias=mapping.offset[16:22];scale=mapping.scale[16:22]
    posture=(np.asarray(candidate["q_rad"])-arm_bias)/scale
    home=(world.m.key("home").qpos[mapping.q[16:22]]-arm_bias)/scale
    phase=world.teacher.phase;t=world.d.time
    # Keep a dynamic margin from the static optimizer solution near joint limits.
    # Each of the two physical configurations has one distinct ramp and amplitude.
    fraction,ramp=(.78,2.0) if selected=="look0" else (.90,2.6)
    posture=home+fraction*(posture-home)
    if phase in ("approach_base","settle"):
        cmd[2:8]=home+smooth(t/ramp)*(posture-home)
        if t<ramp:cmd[:2]=0.
        elif t<ramp+.3:cmd[:2]*=smooth((t-ramp)/.3)
    elif phase=="pregrasp":
        # The original phase interpolation continues; blend into that current
        # reference, retaining real jaw semantics and hard joint limits.
        dt=max(0.,t-world.teacher.phase_start)
        cmd[2:8]=posture+(cmd[2:8]-posture)*smooth(dt/.9)
    return cmd

def solve(root,side):
    scene=scenes()["tr_nominal"];cfg=teacher_config(side,25,scene)
    path=verified_file(Path("/root/autodl-tmp/mm04-20261201/B/collector-cache"),scene,side,25,cfg)
    m=mj.MjModel.from_binary_path(str(path)) if path else build(cfg)
    d,_,_=continuous_initial(m,cfg,None);park=d.qpos.copy();s=WristSensors(m,cfg["handle_site"],None,128)
    mp=s.mapping;ix=mp.q[16:22];home=park[ix].copy();low=mp.offset[16:22]-mp.scale[16:22];high=mp.offset[16:22]+mp.scale[16:22]
    sites={"grip":m.site(cfg["handle_site"]).id}
    station=np.array(cfg["base_xyz_m"][:2]);travel=station-park[:2]
    def pairs():
        return {tuple(sorted((int(c.geom1),int(c.geom2)))) for c in d.contact if c.dist<-.0001}
    original=pairs()
    def setq(q,u):
        d.qpos[:]=park;d.qpos[:2]+=u*travel;d.qpos[ix]=q;mj.mj_forward(m,d)
    def error(q,offset,reg):
        terms=[]
        for u in (0.,1.):
            setq(q,u)
            uv,z=project_points(m,d,d.site_xpos[sites["grip"]][None,:],128)
            terms.extend(np.clip((uv[0]-[63.5,63.5+offset])/64,-5.,5.))
            terms.append(max(0.,.18-z[0])*3.)
        return np.r_[terms,reg*((q-home)/mp.scale[16:22])]
    configs=[(0.,.045,[0,0,0,0,.8,0]),(-10.,.035,[0,.45,-.35,0,.65,0]),(8.,.05,[.1,.4,-.5,.15,.85,0]),
             (0.,.075,[-.15,.7,-.6,-.2,1.,0]),(-8.,.09,[0,.55,.22,0,1.25,0]),(6.,.065,[0,.15,-.55,.2,1.3,.05])]
    rows=[]
    for i,(offset,reg,dq) in enumerate(configs):
        solution=least_squares(lambda q:error(q,offset,reg),np.clip(home+dq,low+.006,high-.006),
                            bounds=(low+.005,high-.005),max_nfev=70,ftol=1e-7,xtol=1e-7)
        q=solution.x;collisions=set();parts=[]
        for alpha in np.linspace(0,1,17):
            setq(home+(q-home)*alpha,0.);collisions.update(pairs()-original)
        for u in (0.,.25,.5,.75,1.):
            setq(q,u);collisions.update(pairs()-original)
            rgb,depth,valid=s.image(d.qpos,d.qvel);f=coverage(m,s.scratch,side,sites["grip"],depth,valid)
            parts.append(dict(base_path_fraction=u,**f))
        rows.append(dict(index=i,q_rad=q.tolist(),joint_sweep_collision_pairs=[list(x) for x in sorted(collisions)],limits_clear=True,
                         least_squares_evals=solution.nfev,center_count=sum(p["center_visible"] for p in parts),
                         partial_grip_count=sum(p["partial_grip_visible"] for p in parts),views=parts,joint_travel=float(np.linalg.norm(home-q))))
    # Retain entire finite set even if none has full target visibility.
    order=sorted(rows,key=lambda row:(bool(row["joint_sweep_collision_pairs"]),-row["partial_grip_count"],-row["center_count"],row["joint_travel"]))
    setq(home,0.);_,depth,valid=s.image(d.qpos,d.qvel);reference=coverage(m,s.scratch,side,sites["grip"],depth,valid)
    s.close()
    return dict(side=side,home=home,home_view=reference,candidates=rows,
                selected={f"look{i}":order[i] for i in range(2)})
def main(root):
    root=Path(root)
    if (root/"A/kinematic.json").exists():return
    from datetime import datetime,timezone
    write(root/"A/static-start.json",dict(utc=datetime.now(timezone.utc).isoformat(),native_steps=0,candidates_per_side=6))
    rows=[solve(root,side) for side in ("pull","push")]
    write(root/"A/kinematic.json",dict(native_steps=0,rendered_resolution=128,side_results=rows,selected={r["side"]:r["selected"] for r in rows},
          mode="bounded kinematic least-squares proposals and actual static wrist RGB-D; separate original-judge dynamic qualification"))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,required=True);main(p.parse_args().root)

