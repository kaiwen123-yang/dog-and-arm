"""Re-encode train-only observations from frame zero, at the fixed behavior width."""
import fcntl
from pathlib import Path
import numpy as np
import torch
from scripts.multimodal.mm04_de import instruction
from scripts.multimodal.mm05_common import *
from scripts.multimodal.mm05_policy import Group


def torch_load(path):return torch.load(path,map_location="cpu",weights_only=False)


def raw_obs(arr,i):
    ix=int(arr["image_index"][i])
    new=i==0 or ix!=arr["image_index"][i-1]
    image=tuple(arr[k][ix] for k in ("rgb","depth","depth_valid")) if new else None
    return dict(p=arr["proprio"][i],prev=arr["previous_action"][i],time=float(arr["t"][i]),image=image,image_t=float(arr["image_t"][ix]))


def table(ident,paths,geometry):
    out=[]
    group=Group(ident)
    for pos in range(0,len(paths),16):
        chunk=paths[pos:pos+16];arrays=[];members=[];steps=[];targets=[];fields=[]
        for ep in chunk:
            meta=read(ep/"metadata.json")
            if meta["split"]!="train" or meta["scene_id"] not in TRAIN or meta.get("parent_clock_start_s",0.)!=0:
                raise ValueError(f"Invalid training source {ep}")
            keys="proprio previous_action t image_index image_t rgb depth depth_valid expert_request expert_action_target expert_label_valid substeps".split()
            a={k:np.load(ep/(k+".npy"),mmap_mode="r") for k in keys}
            if abs(a["t"][0])>1e-8 or len(a["t"])!=len(a["substeps"])+1:raise ValueError(ep)
            arrays.append(a);members.append(meta)
            n=len(a["substeps"]);steps.append(n)
            t=dict(label=(np.column_stack((a["expert_request"],a["expert_action_target"][:,16:]))/SCALE).clip(-1,1).astype("f"),
                   valid=np.array(a["expert_label_valid"],bool),substeps=np.array(a["substeps"]),source=str(ep))
            if geometry:
                with np.load(PREV/"C/labels"/(ep.parent.name+".npz")) as f:
                    if str(f["source"])!=str(ep):raise ValueError(ep)
                    t.update(geo=f["targets"],mask=f["mask"])
            targets.append(t);fields.append({k:[] for k in ("state","base","causal")})
        group.reset({k:x["task_text"] for k,x in enumerate(members)})
        for i in range(max(steps)):
            obs={k:raw_obs(a,i) for k,a in enumerate(arrays) if i<steps[k]}
            for k,p in group.observe(obs).items():
                for name,lst in fields[k].items():lst.append(p[name].copy())
        out.extend([t|{k:np.array(v) for k,v in f.items()} for t,f in zip(targets,fields)])
    return out


def data(ident,seed,geometry=False):
    if geometry:
        members=[Path(p) for p in read(PREV/"inputs/c-members.json")]
    else:
        members=[LEGACY/f"B/teachers/teacher_26112600_tr_nominal_{side}{goal}/episode" for side,goal in TASKS]
    key=signature([ident["high_sha"],ident["actuation_low_sha"],PROTOCOL,list(map(str,members)),geometry])
    folder=ROOT/"inputs/features"/key
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/"members.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for i in range(0,len(members),16):
            chunk=members[i:i+16]
            path=folder/f"part{i:03d}.pt"
            if not path.exists():
                from scripts.multimodal.mm03_a_train import save
                save(path,table(ident,chunk,geometry))
        write(folder/"members.json",dict(seed=seed,identity=ident,train_episodes=members,geometry=geometry,protocol=PROTOCOL))
    return [row for p in sorted(folder.glob("part*.pt")) for row in torch_load(p)]


def common_labels(seed,block):
    if block<=1:return []
    parent=min(block-1,2)
    if parent==2:
        manifest=ROOT/f"D/frozen-BC-members/{seed}.json"
        if manifest.exists():
            rec=read(manifest)
            if rec["membership_sha"]!=signature(rec["members"]):raise ValueError("BC membership changed")
            return list(map(Path,rec["members"]))
    return sorted((ROOT/f"D/main/M05-BC/{seed}/block{parent}").glob("rollouts/*/common_labels.npz"))


def bc_pool(ident,seed,block):
    rows=data(ident,seed)
    fields=("state","base","label")
    sources=[r["source"] for r in rows]
    parts={k:[r[k][r["valid"]] for r in rows] for k in fields}
    if block>1:
        for file in common_labels(seed,block):
            with np.load(file) as p:
                for k in fields:parts[k].append(p[k])
            sources.append(str(file))
    # Match the BC pool and index stream for all methods within the same seed and block.
    return {k:torch.as_tensor(np.concatenate(v),device="cuda") for k,v in parts.items()},signature(sources)
