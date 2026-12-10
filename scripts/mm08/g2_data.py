"""Immutable matched P6-v2 train data for absolute, per-step local and handle-frame IK policies."""
import numpy as np
from scripts.mm08.io8 import *
from scripts.mm08.runtime import mutex
from scripts.mm08.control import geom,encode_local,Rotation
from scripts.multimodal.obs_native import World
import mujoco as mj
DATA=R/"advance/data"
def gate():
    q=read(R/"gates/G2.json")["evidence"]
    assert q["qualification"]==[256,256,256] and q["recovery"]==[96,96,96] and q["passed"]
    assert sha(REPO/REG["formal"]["judge_path"])==REG["formal"]["judge_sha256"]
def encode(path,job,w):
    x=np.load(path/"labels.npy");assert x.shape[1]==122
    with np.load(path/"motion.npz") as m:q=m["qpos"][:-1]
    assert len(x)==len(q)
    mp=w.writer.mapping;off=mp.offset[16:22];scale=mp.scale[16:22]
    arm=w.teacher.arm;ik=arm.ik
    y=x[:,111:120].copy();b=y.copy();t=y.copy()
    b[:,2:8],clipped=encode_local((q[:,ik.q]-off)/scale,y[:,2:8],scale,w.cfg.get("arm_joint_rate_rad_s",1.4))
    # Batched poses from the same measured q. Only the commanded arm changes.
    p=[];rot=[];goal=[];rot_goal=[]
    for pose,z in zip(q,y):
        w.d.qpos[:]=pose;mj.mj_kinematics(w.m,w.d)
        p.append(w.d.site_xpos[arm.grasp_id].copy());rot.append(w.d.site_xmat[arm.grasp_id].copy())
        w.d.qpos[ik.q]=off+scale*z[2:8];mj.mj_kinematics(w.m,w.d)
        goal.append(w.d.site_xpos[arm.grasp_id].copy());rot_goal.append(w.d.site_xmat[arm.grasp_id].copy())
    T=np.array(rot).reshape(-1,3,3);U=np.array(rot_goal).reshape(-1,3,3)
    # g[3:] = log(R_handle^T R_tcp) in the stored input.
    rt=Rotation.from_rotvec(x[:,104:107]).as_matrix()@T.transpose(0,2,1)
    pos=np.einsum("nij,nj->ni",rt,np.subtract(goal,p))
    dr=rt@U@T.transpose(0,2,1)@rt.transpose(0,2,1)
    t[:,2:8]=np.clip(np.c_[pos/.01,Rotation.from_matrix(dr).as_rotvec()/.05],-1,1)
    assert np.all(np.isfinite(x)) and np.all(np.isfinite(t))
    return dict(x=x[:,:111].astype("f"),y=np.stack([y,b,t]),phase=x[:,121].astype('i'),valid=x[:,120].astype(bool),clipped=clipped)
def main():
    gate();worlds={};splits=read(R/"splits/train.json")
    assert sha(R/"splits/train.json")==read(R/"splits/lock.json")["panels"]["train"]["sha"]
    meta=[]
    for i in range(256):
        p=R/f"cases/newlabels-{i:04}";part=DATA/f"train-{i:04}.npz";record=part.with_suffix(".json")
        while not (p/"result.json").is_file():
            if (R/"STOP").exists():return
            if (p/"fault.json").exists():raise ValueError(f"missing label source {i}")
            time.sleep(8)
        row=read(p/"result.json");spec=read(p/"spec.json")
        assert row["mode"]=="v2" and row["split"]=="train" and spec["lead"]==.003 and row["draw"]==splits[i]["id"] and row["actor_sha"] is None
        if record.exists():
            item=read(record)
            assert item["sha256"]==sha(part) and item["labels"]==sha(p/"labels.npy")
        else:
            task=i%4
            if task not in worlds:worlds[task]=World(R,splits[i])
            arrays=encode(p,splits[i],worlds[task])
            with atomic(part) as f:np.savez(f,**arrays)
            item=dict(id=row["draw"],task=row["task"],sha256=sha(part),labels=sha(p/"labels.npy"),rows=len(arrays["x"]),valid=int(arrays["valid"].sum()),ok=row["success"])
            write(record,item)
        meta.append(item)
        if len(meta) in (64,256):
            assert len({v["id"] for v in meta})==len(meta)
            seal(DATA/f"lock-{len(meta)}.json",dict(teacher="P6-v2 3mm qualified",samples=meta,g2=sha(R/"gates/G2.json"),encoder=sha(__file__),inputs="legal 83 + image age, dt + oracle[0:16] + handle translation 3 + axis log 3 + hinge 3 + missing bit",targets=REG["variants"]))
        write(DATA/"progress.json",dict(at=now(),episodes=len(meta),valid=sum(x["valid"] for x in meta)))
    for v in worlds.values():v.close()
if __name__=="__main__":
    with mutex(DATA/"lock",False):main()
