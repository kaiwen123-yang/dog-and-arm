"""Build immutable, episode-disjoint causal sequences, including the actual prefix of each suffix."""
from collections import Counter
import os
from pathlib import Path
import sys
import numpy as np
from scripts.mm07.common import ABI, FROZEN, OLD, ROOT, TASKS, digest, lock_splits, now, read, sha_columns, signature, write

def feature_arrays(ep):
    meta=read(ep/"metadata.json")
    load=lambda k:np.load(ep/(k+".npy"),mmap_mode="r")
    y=load("expert9")
    n=len(y)
    t=load("t")[:n]
    age=t-load("image_t")[load("image_index")[:n].astype(int)]
    dt=np.diff(t,prepend=t[0]-.02)
    if (age < -1.e-7).any() or (age>.10001).any() or (dt<=0).any() or (dt>.02001).any():
        raise ValueError(f"Noncausal timestamps at {ep}")
    task=TASKS.index((meta["side"],meta["target_deg"]))
    lang=np.broadcast_to(np.eye(4,dtype="f")[task],(n,4))
    x=np.column_stack((load("proprio")[:n],load("previous_action")[:n],load("executor")[:n],lang,
                       age/.1,dt/.02,load("oracle")[:n])).astype("f")
    valid=load("high9_valid") & np.isfinite(y).all(1) & load("valid_transition")
    return x,np.asarray(y),np.asarray(valid),np.asarray(load("judge_phase"),dtype="i1"),np.asarray(load("high9_applied")),meta

def pack(ep, source, suffix=0, *, require_train=True):
    x,y,valid,phase,applied,meta=feature_arrays(ep)
    if require_train and meta["draw"]["split"]!="train":
        raise ValueError(f"Nontraining split at {ep}")
    if not 0<=suffix<len(y):
        raise ValueError(f"Incorrect suffix at {ep}")
    valid[:suffix]=False
    teacher=np.load(ep/"execution_source.npy",mmap_mode="r").astype(bool)
    # Only contiguous, unperturbed teacher execution has teacher futures.
    # A clean query along a student/noisy trajectory only supervises that instant.
    if source not in ("teacher","clean_teacher_suffix"):
        teacher[:]=False
    key=sha_columns((x,y,valid,phase,teacher,applied))
    dest=ROOT/"data/shards"/key
    if not (dest/"ready.json").exists():
        dest.mkdir(parents=True,exist_ok=True)
        for k,arr in dict(x=x,y=y,valid=valid,phase=phase,teacher=teacher,applied=applied).items():
            with (dest/(k+".part")).open("wb") as f:np.save(f,arr)
            (dest/(k+".part")).replace(dest/(k+".npy"))
        write(dest/"ready.json",dict(key=key,episode=str(ep),metadata_sha=digest(ep/"metadata.json"),
              abi=ABI,source=source,side=meta["side"],goal=meta["target_deg"],draw=meta["draw"]["id"],
              task=TASKS.index((meta["side"],meta["target_deg"])),rows=len(y),valid=int(valid.sum()),loss_from=suffix))
    return read(dest/"ready.json"),x,y,valid,phase,applied

def legacy():
    target=ROOT/"data/base.json"
    if target.exists():return
    lock_splits()
    teacher=list(sorted((OLD/"B/full").glob("*/result.json")))
    student=list(sorted((OLD/"C/O-ANA").glob("170*/r[1-4]/dagger/[0-9]*/result.json")))
    if len(teacher)!=512 or len(student)!=1536:
        raise ValueError((len(teacher),len(student)))
    members=[];counts=Counter(); total=0
    sx=np.zeros(110);sx2=np.zeros(110)
    sums=np.zeros((4,12,9));ss=np.zeros((4,12,9,9));ns=np.zeros((4,12),dtype=np.int64)
    clip=np.zeros((3,110),dtype=np.int64)
    import torch
    priors=[torch.load(p["policy"],map_location="cpu",weights_only=False) for p in FROZEN["packages"]]
    for k,path in enumerate(teacher+student):
        row=read(path); source="teacher" if k<len(teacher) else "student"
        if row["origin"]!="frame0" or row["draw"]["split"]!="train":raise ValueError(path)
        m,x,y,valid,phase,applied=pack(path.parent/"episode",source)
        members.append(m);total+=len(x)
        xx=x.astype("d");sx+=xx.sum(0);sx2+=np.square(xx).sum(0)
        for a,pkg in enumerate(priors):
            clip[a]+=np.sum(abs((x-np.asarray(pkg["mean"]))/np.asarray(pkg["std"]))>12,0)
        err=(applied-y).astype("d")
        for phase_id in np.unique(phase[valid]):
            mask=valid & (phase==phase_id); counts[(m["task"],source,int(phase_id))]+=int(mask.sum())
            if source=="student":
                z=err[mask];cell=(m["task"],int(phase_id));ns[cell]+=len(z);sums[cell]+=z.sum(0);ss[cell]+=z.T@z
        if k%32==0:write(ROOT/"data/preparing.json",dict(episodes=k+1,of=2048,rows=total,at=now()))
    n=np.maximum(ns,1)[...,None]
    mu=sums/n;cov=ss/n[...,None]-mu[:,:,:,None]*mu[:,:,None,:]
    write(ROOT/"data/dart.json",dict(units="SI base, normalized absolute joint targets",count=ns,mean=mu,covariance=cov,
        empty_cell="nearest observed phase of the same task, separate provenance",source="valid legacy training student minus clean expert9"))
    mean=sx/total;std=np.sqrt(np.maximum(0,sx2/total-mean*mean)).clip(.01)
    meta=read(teacher[0].parent/"episode/metadata.json"); arm=meta["action_channels"][16:22]
    record=dict(abi=ABI,at=now(),members=members,sha256=signature([m["key"] for m in members]),teacher=512,dagger=1536,
        rows=total,valid=sum(m["valid"] for m in members),normalizer=dict(mean=mean,std=std,rows=total),
        arm_offset=[a["offset"] for a in arm],arm_scale=[a["scale"] for a in arm],source_physical_decisions_charged=0)
    write(ROOT/"checks/legacy_normalization.json",dict(frozen=[p["sha256"] for p in FROZEN["packages"]],rows=total,clip_by_axis=clip,
          valid_by_task_source_phase={"/".join(map(str,k)):v for k,v in counts.items()},dart_counts=ns))
    write(target,record)
    print("Published immutable corpus",record["sha256"],record["rows"],flush=True)

if __name__=="__main__":legacy()
