"""Finite prewarming of imminent CUR starts from immutable real teacher histories."""
import argparse
import fcntl
from pathlib import Path
import time
import numpy as np
import torch
from scripts.multimodal.mm05_common import REPO,read,write,digest,signature
from scripts.multimodal.mm05_data import raw_obs
from scripts.multimodal.mm03_a_train import save
from scripts.multimodal.mm04_de import instruction
from scripts.multimodal.mm06_policy import Group06
from scripts.multimodal.mm06_reward import ROOT
from scripts.multimodal.mm06_rollout import point_order
from scripts.multimodal.mm06_fixed_graph import Fixed06
from scripts.multimodal.mm06_verify_graph import equal

SLOTS=(1,3,5)
FIELDS=("hist","prev","last_t","fresh","text","visual","hidden","previous_dt")
def cache_file(checksum,point,k):
    p=Path(point["path"]);st=p.stat()
    h=signature([checksum,str(p),st.st_size,st.st_mtime_ns,point["tick"],k])
    return ROOT/"D/prefix-cache"/checksum[:16]/(h+".pt")

def lane(group,k):
    out={}
    for name in FIELDS:
        d=getattr(group,name)
        value=d[:,k] if name=="hidden" else d[k]
        out[name]=value.detach().cpu().clone() if torch.is_tensor(value) else value.copy()
    return out

def capture(group,fixed,pairs):
    # Padded rows retain their original indices. Each history starts at actual frame zero.
    group.reset({k:instruction(p["side"],p["goal"]) for k,p in pairs})
    arrays={}
    for k,p in pairs:
        if p.get("raw_snapshot_prefix"):raise ValueError("Use online full-history loader for student prefixes")
        ep=Path(p["path"]).parent/"episode"
        arrays[k]={v:np.load(ep/(v+".npy"),mmap_mode="r") for v in
                   "proprio previous_action t image_index image_t rgb depth depth_valid".split()}
    for step in range(max(p["tick"] for _,p in pairs)):
        obs={k:raw_obs(arrays[k],step) for k,p in pairs if step<p["tick"]}
        fixed.observe(obs)
    return {k:lane(group,k) for k,_ in pairs}

def source_check(selected):
    rec=read(ROOT/"F/performance/graph-readback.json")
    if not rec["approved"] or any(digest(REPO/"scripts/multimodal"/name)!=sha for name,sha in rec["source"].items()):
        raise ValueError("Prewarm requires source-verified padded16 inference")
    if not any(r["checkpoint_sha256"]==selected["sha256"] and r["exact"] for r in rec["rows"]):raise ValueError("Unverified parent")
    return rec["source"]

def approve(group,fixed,points,checksum,base,source):
    proof=base/"parity.json"
    if proof.exists():
        r=read(proof)
        if r["parent"]!=checksum or r["graph"]!=source or not r["exact"]:raise ValueError("Changed prefix verification")
        return
    existing=[]
    for k in SLOTS:
        for p in points:
            f=cache_file(checksum,p,k)
            if f.is_file() and all(p["path"]!=j[1]["path"] for j in existing):
                existing.append((k,p,f));break
    # At startup a slot may have no prior cache. Prove the exact assigned lane against a
    # scalar eager reconstruction using a short, real prefix of the same immutable dataset.
    fallback=min((p for p in points if p["tick"]>0),key=lambda p:p["tick"])
    assigned={k for k,_,_ in existing}
    for k in SLOTS:
        if k not in assigned:existing.append((k,fallback,None))
    actual=capture(group,fixed,[(k,p) for k,p,_ in existing]);examples=[]
    for k,p,f in existing:
        if f is not None:expect=torch.load(f,map_location="cpu",weights_only=False)
        else:
            ref=Group06(base.parents[2]/"H06-common"/base.name/"best.pt")
            ref.reset({k:instruction(p["side"],p["goal"])})
            ref.replay_prefix(k,p);expect=lane(ref,k)
        mismatch=[field for field in FIELDS if not equal(expect[field],actual[k][field])]
        if mismatch:raise ValueError(f"Prefix graph drift {k} {p['path']}: {mismatch}")
        examples.append(dict(path=p["path"],slot=k,tick=p["tick"],scalar_source=str(f) if f else "actual eager prefix"))
    write(proof,dict(parent=checksum,graph=source,examples=examples,exact=True))

@torch.no_grad()
def warm(seed,wave):
    selected=read(ROOT/f"H06-common/{seed}/best.json");source=source_check(selected)
    checksum=selected["sha256"];folder=ROOT/f"D/main/M06-CUR/{seed}/block1"
    base=ROOT/f"F/prewarm/{seed}";base.mkdir(exist_ok=True,parents=True)
    target=base/f"wave-{wave:02d}.json"
    with (base/"writer.lock").open("a") as l:
        fcntl.flock(l,fcntl.LOCK_EX)
        if target.exists():return
        if (folder/"complete.json").exists():
            write(target,dict(seed=seed,wave=wave,reason="block1 already closed",created=0,physics=0,updates=0));return
        points=read(folder/"starts.json")["points"]
        cp=folder/"full.pt";consumed=0
        if cp.exists():consumed=int(torch.load(cp,map_location="cpu",weights_only=False)["sampler"]["starts"][1])
        g=Group06(selected["path"]);fx=Fixed06(g);beg=time.perf_counter()
        approve(g,fx,points,checksum,base,source)
        upcoming=[];seen=set()
        for i in range(consumed,consumed+32):
            p=point_order(points,i)
            if p["path"] in seen or p.get("raw_snapshot_prefix"):continue
            seen.add(p["path"])
            if any(not cache_file(checksum,p,k).exists() for k in SLOTS):upcoming.append((i,p))
            if len(upcoming)==3:break
        written=[];reused=0
        for shift in range(3):
            plan=[(SLOTS[(j+shift)%3],p) for j,(_,p) in enumerate(upcoming) if not cache_file(checksum,p,SLOTS[(j+shift)%3]).exists()]
            if not plan:continue
            bank=capture(g,fx,plan)
            for k,p in plan:
                path=cache_file(checksum,p,k);path.parent.mkdir(exist_ok=True,parents=True)
                # The live learner owns any in-flight point. Never make a trainer wait for prewarming.
                with path.with_suffix(".lock").open("a") as lk:
                    try:fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    except BlockingIOError:
                        reused+=1;continue
                    if path.exists():reused+=1;continue
                    save(path,bank[k]);written.append(str(path))
        write(target,dict(seed=seed,wave=wave,parent=checksum,from_restored_count=consumed,selected_starts=upcoming,
            created=len(written),paths=written,concurrent_or_existing=reused,seconds=time.perf_counter()-beg,
            physics_substeps=0,optimizer_updates=0,scope="next distinct starts from the registered deterministic live order"))
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--seed",type=int,choices=(1701,1702,1703),required=True)
    ap.add_argument("--wave",type=int,choices=range(6),required=True);a=ap.parse_args();warm(a.seed,a.wave)

