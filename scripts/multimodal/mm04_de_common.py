"""Common causal correction members and per-episode recurrent features for MM04 D and E."""
from pathlib import Path
import os
import numpy as np
from scripts.multimodal.mm03_b import freeze_file

def frames(base,ep):
    from scripts.multimodal.mm04_de import read
    meta=read(ep/"metadata.json")
    if meta["split"]!="train" or meta.get("case_result",{}).get("evaluation",False):
        raise ValueError("Only training episodes are admitted")
    def arr(k): return np.load(ep/(k+".npy"),mmap_mode="r")
    stamps=arr("t")
    ids=arr("image_index")
    imgs=[arr(k) for k in ("rgb","depth","depth_valid")]
    exposures=arr("image_t")
    p=arr("proprio"); prev=arr("previous_action")
    base.reset(meta["task_text"])
    for i,t in enumerate(stamps):
        ix=ids[i]
        obs=dict(p=np.array(p[i]),prev=np.array(prev[i]),image=tuple(np.array(x[ix]) for x in imgs) if not i or ix!=ids[i-1] else None,
                 time=float(t),image_t=float(exposures[ix]))
        s,b=base.feature(obs)
        yield i,s,b,float(t-exposures[ix])

def common_parent(root,seed,block):
    """Predetermine the common corrective source from the registered continuation decisions."""
    import json
    if block<=1:return root/f"D/r59/r59/seed{seed}/block0"
    for candidate in reversed(range(1,block)):
        base=root/f"D/main/M-BC/seed{seed}/block{candidate}"
        if candidate==1:return base
        decision=root/f"D/review/M-BC/block{candidate-1}/review.json"
        if decision.is_file():
            if seed in json.loads(decision.read_text())["next_seeds"]:return base
            continue
        closed=root/"D/review/M-BC/closed.json"
        if closed.exists() and json.loads(closed.read_text())["block"]<candidate:continue
        return base
    raise ValueError((seed,block))

def current_bc(a,base,identity,bank):
    """One common frozen BC pool. All arms replay identical label indices including real student states."""
    import fcntl
    from scripts.multimodal.mm04_de import dest,read
    folder=a.root/"D/shared"/identity["parent_sha256"][:16]/f"bc-rows-{a.seed}-{a.block}"
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/"build.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        cache=folder/"rows.npz"
        if not cache.exists():
            parent=common_parent(a.root,a.seed,a.block)
            if a.block>1 and (not (parent/"actual.json").is_file() or read(parent/"actual.json")["state"]!="completed"):
                raise FileNotFoundError(f"Awaiting registered common BC block: {parent}")
            rows=sorted((parent/"episodes").glob("ep*/episode/metadata.json"))
            if not rows: raise FileNotFoundError("No current student correction episodes")
            rows=rows[:12]
            freeze_file(folder/"members.json",[str(p.parent) for p in rows])
            fields={k:[bank[k]] for k in ("state","base","label","valid")}
            from scripts.multimodal.mm04_de_learning import SCALE
            for path in rows:
                ep=path.parent
                sources=np.load(ep/"execution_source.npy")
                labels=np.column_stack((np.load(ep/"expert_request.npy"),np.load(ep/"expert_action_target.npy")[:,16:]))/SCALE
                valid=np.load(ep/"expert_label_valid.npy") & (np.load(ep/"substeps.npy")==10) & (sources==0)
                s,b=[],[]
                for i,f,h,_ in frames(base,ep):
                    if i<len(valid) and valid[i]: s.append(f); b.append(h)
                if len(s):
                    for k,v in zip(fields,(s,b,labels[valid],np.ones(len(s),bool)),strict=True): fields[k].append(v)
            if len(fields["state"])==1: raise ValueError("No valid student labels in the frozen BC pool")
            np.savez(folder/"building.npz",**{k:np.concatenate(v) for k,v in fields.items()})
            os.replace(folder/"building.npz",cache)
    with np.load(cache) as f: return {k:f[k] for k in f}
