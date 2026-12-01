"""One public, paired frame-zero evaluation on the unchanged MM03 door judge."""
import argparse
from collections import deque
import itertools
import json
from pathlib import Path
from types import SimpleNamespace
import hashlib

import mujoco as mj
import numpy as np
import torch

from learning.b0.physics import build
from learning.multimodal.judge import DoorTaskJudge
from scripts.b0.eval_contact_segments import continuous_initial
from scripts.multimodal.collect import instruction
from scripts.multimodal.collect_feasibility import teacher_config
from scripts.multimodal.mm02_physics import scenes, emit
from scripts.multimodal.mm03_b_physics import BWriter
from scripts.multimodal.mm04_b import HomeLow
from scripts.multimodal.mm04_c import OnlineBelief


def oracle_geometry(m,d,cfg,judge,side,goal):
    # The diagnostic receives only the geometry fields available as supervised
    # targets offline. It never receives the judge phase, contact or progress.
    R=d.xmat[m.body("m1_base_link").id].reshape(3,3)
    T=d.site_xmat[judge.tcp].reshape(3,3)
    point=d.site_xpos[judge.handle]
    grip=m.geom("door_single_"+("front" if side=="pull" else "back")+"_handle_grip").id
    axis=d.geom_xmat[grip].reshape(3,3)[:,2]
    return np.r_[(point-d.xpos[m.body("m1_base_link").id])@R,(point-d.site_xpos[judge.tcp])@T,
        axis@R,axis@T,d.xaxis[judge.hinge.id]@R,d.qpos[judge.hinge.qposadr.item()],np.deg2rad(goal),
        R[:,0]@d.qvel[:3],R[2]@d.qvel[3:6],(np.r_[judge.station-d.qpos[:2],0.]@R)[:2],
        (np.r_[judge.parking-d.qpos[:2],0.]@R)[:2]].astype("f")


@torch.inference_mode()
def evaluate(args, condition=None, destination=None):
    if mj.__version__!="3.3.0": raise RuntimeError("The registered native plant requires MuJoCo 3.3.0")
    torch.set_num_threads(1)
    side,goal,scene=condition or list(itertools.product(("pull","push"),(15,25),("tr_nominal","va_pose")))[args.index]
    folder=args.root/"C"/args.variant/f"seed{args.seed}"
    out=destination or folder/"development"/f"{args.index:02d}"
    out.mkdir(parents=True,exist_ok=True)
    if (out/"result.json").exists(): return json.loads((out/"result.json").read_text())
    actor=OnlineBelief.load(folder/"full.pt","cpu")
    low=HomeLow.load(args.low,"cpu")
    actor.reset(instruction(side,goal))
    settings=scenes()[scene]
    cfg=teacher_config(side,goal,settings)
    model=build(cfg)
    d,_,_=continuous_initial(model,cfg,None)
    # Kinematics after mj_step can describe the previous step. Compute all
    # online oracle labels on a separate scratch state aligned with the image.
    scratch=mj.MjData(model) if args.variant=="oracle" else None
    judge=DoorTaskJudge(model,cfg,side,goal)
    writer=BWriter(model,cfg,settings,side,goal,f"mm04_C_{args.variant}_{args.seed}_{args.index:02d}","pure")
    prev=np.zeros(23,dtype="f")
    h,past=deque(maxlen=10),deque(maxlen=10)
    ticks=0
    try:
        while not judge.passed and not judge.failure:
            t=float(d.time)
            p,image=writer.boundary(t,d.qpos,d.qvel)
            geom=None
            if scratch is not None:
                scratch.qpos[:]=d.qpos; scratch.qvel[:]=d.qvel
                mj.mj_kinematics(model,scratch)
                geom=oracle_geometry(model,scratch,cfg,judge,side,goal)
            _,high=actor.step(p,prev,image,t,writer.arrays["image_t"][-1],geom)
            for _ in range(10 if not h else 1):
                h.append(p.copy());past.append(prev.copy())
            legs=low(torch.tensor(np.stack(h))[None],torch.tensor(np.stack(past))[None],torch.tensor(high[:2])[None])
            raw=np.r_[legs[0].numpy(),high[2:]]
            if not np.isfinite(raw).all(): raise FloatingPointError("Nonfinite task head or wheel/leg policy")
            actual=raw.clip(-1,1)
            m=writer.mapping
            target=m.offset+m.scale*actual
            writer.action(raw,actual,target,judge.phase,False)
            writer.arrays["execution_source"].append(0)
            for sub in range(10):
                q,v=d.qpos.copy(),d.qvel.copy()
                d.ctrl[m.actuator_ids]=target*m.finger_factor+d.qfrc_bias[m.dof]*m.bias_gain
                mj.mj_step(model,d)
                c=judge.observe(d,q,v)
                writer.substep(d.ctrl[m.actuator_ids],c.finger_normal)
                if judge.failure or judge.passed: break
            prev=actual
            ticks+=1
        writer.boundary(float(d.time),d.qpos,d.qvel)
        result=dict(**judge.result(),control_intervals=ticks,teacher_steps=0,
                    ordered_event_count=len(judge.events),scene=scene,side=side,goal=goal,
                    variant=args.variant,seed=args.seed,deployable=args.variant!="oracle",
                    low=str(args.low),high=str(folder/"full.pt"),source="oracle_geometry" if scratch is not None else "pure_frame0")
        if judge.passed and scratch is None:
            episode=out/"episode"
            if not episode.exists(): writer.save(episode,True,None)
            from scripts.multimodal.mm03_videos import render
            temp=out/"physics.json"
            emit(temp,result)
            render(temp,episode,out/"same-episode-1080p25.mp4",f"C-{args.variant}",False)
        emit(out/"result.json",result)
        if judge.passed and scratch is None and destination is None:
            checkpoint=folder/"full.pt"
            candidate=dict(implementation="belief",checkpoint=str(checkpoint),low=str(args.low),
                method="C-"+args.variant,seed=args.seed,variant=args.variant,
                low_sha256=hashlib.sha256(args.low.read_bytes()).hexdigest(),
                sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest())
            emit(args.root/"success"/f"C-{args.variant}-{args.seed}-{args.index:02d}.json",
                 dict(case=str(out/"result.json"),episode=str(out/"episode"),candidate=candidate,
                      executor="pure_frame0",checkpoint=str(checkpoint)))
        return result
    finally: writer.sensors.close()


def confirm_candidate(root,candidate,destination,scene,side,goal):
    high=Path(candidate["checkpoint"])
    low=Path(candidate["low"])
    expected=root/"C"/candidate["variant"]/f"seed{candidate['seed']}"/"full.pt"
    if (high!=expected or candidate["variant"]=="oracle" or
            hashlib.sha256(high.read_bytes()).hexdigest()!=candidate["sha256"] or
            hashlib.sha256(low.read_bytes()).hexdigest()!=candidate["low_sha256"]):
        raise ValueError("Changed or nondeployable C candidate")
    args=SimpleNamespace(root=root,variant=candidate["variant"],seed=candidate["seed"],low=low,index=0)
    return evaluate(args,(side,goal,scene),destination)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--root",required=True,type=Path)
    ap.add_argument("--variant",required=True,choices=("window","belief","oracle"))
    ap.add_argument("--seed",required=True,type=int)
    ap.add_argument("--low",required=True,type=Path)
    ap.add_argument("--index",required=True,type=int,choices=range(8))
    evaluate(ap.parse_args())

