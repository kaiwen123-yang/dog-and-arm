"""Attach native-pose labels to archived frame-zero training episodes; no integration."""
import argparse
import json
from pathlib import Path
import os

import mujoco as mj
import numpy as np

from learning.b0.physics import build
from learning.multimodal.judge import DoorTaskJudge
from scripts.multimodal.collect_feasibility import teacher_config

# Distances in metres; tangent-sized direction vectors; radians and SI velocity.
FIELDS = ("handle_base_xyz:3", "handle_tcp_xyz:3", "handle_axis_base:3", "handle_axis_tcp:3",
          "hinge_axis_base:3", "hinge_angle:1", "commanded_angle:1", "base_forward_yaw_rate:2",
          "station_body_xy:2", "parking_body_xy:2", "visible:1","since_visible_s:1",
          "previous_finger_contact:2","at_station:1","settled_at_station:1","progress_fraction:1")
SCALES = [.5]*3+[.3]*3+[1.]*9+[.5,.5,.07,.1]+[.5]*4+[1.,2.,1.,1.,1.,1.,1.]
GEO = 23


def target_file(root, ep):
    return root/"C"/"labels"/(ep.parent.name+".npz")


def labels(root,ep,*,public_evaluation=False):
    out=target_file(root,ep)
    out.parent.mkdir(parents=True,exist_ok=True)
    if out.is_file():
        with np.load(out) as pack:
            if str(pack["source"]) != str(ep):
                raise ValueError(f"Episode identity collision: {ep}")
        return
    meta=json.loads((ep/"metadata.json").read_text())
    scope_ok=(meta["split"]=="train" and meta["scene_id"] in ("tr_nominal","tr_offset","tr_load"))
    if public_evaluation:
        scope_ok=meta["scene_id"] in ("tr_nominal","va_pose") and meta.get("case_result",{}).get("role")=="dev"
    if not scope_ok or meta.get("parent_clock_start_s",0.)!=0:
        raise ValueError(f"Only continuous frame-zero train trajectories are admitted: {ep}")
    def arr(key):
        return np.load(ep/(key+".npy"),mmap_mode="r")
    q,v=arr("qpos"),arr("qvel")
    idx,depth,valid=arr("image_index"),arr("depth"),arr("depth_valid")
    tm,stamp=arr("t"),arr("image_t")
    n=len(arr("substeps" if public_evaluation else "expert_request"))
    if tm[0] > 1.e-7 or len(q)!=n+1 or not np.all(np.diff(tm)>0):
        raise ValueError(f"Missing physical prefix: {ep}")
    scene=dict(id=meta["scene_id"],perturbation=meta["perturbation"])
    cfg=teacher_config(meta["side"],meta["target_deg"],scene)
    model=build(cfg)
    d=mj.MjData(model)
    judge=DoorTaskJudge(model,cfg,meta["side"],meta["target_deg"])
    base=model.body("m1_base_link").id
    cam=model.camera("wrist_rgbd").id
    grip=model.geom("door_single_"+("front" if meta["side"]=="pull" else "back")+"_handle_grip").id
    hinge=model.joint("door_single_hinge").id
    f=32./np.tan(np.deg2rad(model.cam_fovy[cam])/2)
    rows=np.zeros((n,len(SCALES)),dtype="f")
    mask=np.ones_like(rows,dtype=bool)
    contact=arr("contact")
    phase=arr("judge_phase") if (ep/"judge_phase.npy").is_file() else arr("phase")
    if not (ep/"judge_phase.npy").is_file():
        from learning.multimodal.judge import PHASES
        phase=np.array([PHASES.index(meta["phases"][i]) for i in phase])
    visible=False
    recent=None
    prev_img=-1
    pixels=[]
    for i in range(n):
        d.qpos[:]=q[i]
        d.qvel[:]=v[i]
        mj.mj_kinematics(model,d)
        mj.mj_comPos(model,d)
        mj.mj_camlight(model,d)
        R=d.xmat[base].reshape(3,3)
        T=d.site_xmat[judge.tcp].reshape(3,3)
        point=d.site_xpos[judge.handle]
        axis=d.geom_xmat[grip].reshape(3,3)[:,2]
        j=int(idx[i])
        if stamp[j] > tm[i]+1.e-7:
            raise ValueError("Exposure from future")
        if j!=prev_img:
            if abs(stamp[j]-tm[i])>1.e-6:
                raise ValueError("No physical state for exposure")
            view=(point-d.cam_xpos[cam]) @ d.cam_xmat[cam].reshape(3,3)
            z=-view[2]
            visible=False
            if z>.05:
                x=int(round(31.5+f*view[0]/z)); y=int(round(31.5-f*view[1]/z))
                if 0<=x<64 and 0<=y<64:
                    region=np.s_[max(0,y-1):min(64,y+2), max(0,x-1):min(64,x+2)]
                    pixel=np.asarray(depth[j][region]); ok=np.asarray(valid[j][region])
                    visible=bool(np.any(ok & (np.abs(pixel-z)<.035)))
                    if visible:
                        recent=float(stamp[j])
                        pixels.append(2*float(model.geom_size[grip,0])*f/z)
            prev_img=j
        st=np.r_[judge.station-q[i,:2],0.] @ R
        park=np.r_[judge.parking-q[i,:2],0.] @ R
        heading=np.arctan2(R[1,0],R[0,0])-judge.yaw
        at=bool(np.linalg.norm(st)<cfg["position_tol_m"] and abs(np.rad2deg(np.arctan2(np.sin(heading),np.cos(heading))))<cfg["heading_tol_deg"])
        slow=np.linalg.norm(v[i,:2])<cfg["settle_speed_m_s"] and abs(np.rad2deg(R[2]@v[i,3:6]))<cfg["settle_yaw_rate_deg_s"]
        rows[i]=np.r_[(point-d.xpos[base])@R,(point-d.site_xpos[judge.tcp])@T,axis@R,axis@T,d.xaxis[hinge]@R,
            q[i,judge.hinge.qposadr.item()],np.deg2rad(meta["target_deg"]),R[:,0]@v[i,:3],R[2]@v[i,3:6],
            st[:2],park[:2],visible,0. if recent is None else min(10.,tm[i]-recent),
            (contact[i-1]>.01) if i else [False,False],at,at and slow,phase[i]/12.]
        mask[i,24]=recent is not None
    tmp=out.with_suffix(".part")
    with tmp.open("wb") as dest:
        np.savez(dest,source=str(ep),targets=rows,mask=mask,fields=FIELDS,visible_fraction=rows[:,23].mean(),
                 median_projected_handle_diameter_px=np.median(pixels) if pixels else np.nan,
                 depth_valid_fraction=valid.mean(),decision_count=n)
    os.replace(tmp,out)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--root",type=Path,required=True)
    ap.add_argument("--episode",type=Path,required=True)
    a=ap.parse_args()
    labels(a.root,a.episode)

