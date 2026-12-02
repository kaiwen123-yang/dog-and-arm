"""Recompute frozen MEM action centers from causal histories for identical off-policy actions."""
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from scripts.multimodal.mm05_common import *
from scripts.multimodal.mm05_data import data,common_labels
from scripts.multimodal.mm05_rollout import prefix
from scripts.multimodal.mm04_de import instruction


@torch.no_grad()
def sequence(adapter,x,h=None,lane=0):
    """Match the deployed one-tick, 16-row GRU arithmetic, including the physical slot."""
    from scripts.multimodal.mm05_task_graph import Graph
    if not len(x):return np.empty((0,9),np.float32),h
    if not hasattr(adapter,"_scan_graph"):
        adapter._scan_x=torch.zeros(16,1,157,device="cuda")
        adapter._scan_h=torch.zeros(1,16,96,device="cuda")
        adapter._scan_graph=Graph(lambda:adapter(adapter._scan_x,adapter._scan_h)[:2])
    xx,hh=adapter._scan_x,adapter._scan_h
    xx.zero_();hh.zero_()
    if h is not None:hh[:,lane:lane+1].copy_(h)
    inp=torch.as_tensor(np.asarray(x),device="cuda",dtype=torch.float32)
    result=torch.empty((len(x),9),device="cuda")
    for i in range(len(x)):
        xx[lane,0].copy_(inp[i])
        delta,nh=adapter._scan_graph.replay();result[i].copy_(delta[lane,0]);hh[:,lane].copy_(nh[:,lane])
    return result.cpu().numpy(),hh[:,lane:lane+1].clone()


def reencode(paths,group,folder):
    if not paths:return []
    # Read earlier shards of a retained episode to recover its own frame-zero hidden.
    locations=sorted({Path(p).parent.parent for p in paths})
    output=Path(folder)/"reencoded";output.mkdir(exist_ok=True,parents=True)
    wanted=set(map(str,paths));hidden={};made={}
    pts={p["path"]:p for p in read(ROOT/"D/bank/ready.json")["points"]}
    if (ROOT/"E/withdrawal/ready.json").exists():
        pts.update({p["path"]:p for p in read(ROOT/"E/withdrawal/ready.json")["points"]})
    for root in locations:
        for src in sorted(root.glob("*/rows.npz")):
            existing=str(src) in wanted
            with np.load(src) as f:
                ids=f["episode_id"];raw=f["obs"];nxt=f["next_obs"];base=f["base"].copy();nb=f["next_base"].copy()
                for ep in np.unique(ids):
                    sel=np.flatnonzero(ids==ep)
                    lane=int(f["lane"][sel[0]]) if "lane" in f else 0
                    if ep not in hidden:
                        p=str(f["teacher_start"][sel[0]])
                        group.reset({lane:instruction(str(f["side"][sel[0]]),int(f["goal"][sel[0]]))})
                        if p:prefix(group,lane,pts[p])
                        hidden[ep]=group.aug_hidden[:,lane:lane+1].clone()
                    if len(sel)>1 and not np.array_equal(nxt[sel[:-1]],raw[sel[1:]]):raise ValueError("Broken causal successor")
                    delta,hidden[ep]=sequence(group.adapter,raw[sel],hidden[ep],lane)
                    final,_=sequence(group.adapter,nxt[sel[-1]:sel[-1]+1],hidden[ep],lane)
                    base[sel]+=delta
                    nb[sel]+=np.concatenate((delta[1:],final))
                    if f["terminated"][sel[-1]] or f["truncated"][sel[-1]]:hidden.pop(ep,None)
                if existing:
                    dest=output/signature(str(src))[:24];dest.mkdir(exist_ok=True)
                    target=dest/"rows.npz"
                    if not target.exists():
                        ar={k:f[k] for k in f.files};ar.update(base=base,next_base=nb)
                        np.savez_compressed(target,**ar)
                    meta=read(src.parent/"identity.json")
                    write(dest/"identity.json",meta|dict(reencoded=str(src),frozen_adapter=True,adapter_sha=group.adapter.source_sha,observer_sha=None))
                    made[str(src)]=str(target)
    return [made[str(p)] for p in paths]


def adapted_bc(ident,seed,block,group,folder):
    fields={k:[] for k in ("state","base","label")}
    teachers=data(ident,seed)
    sources=[r["source"] for r in teachers]
    for lane,ep in enumerate(teachers):
        key=signature([group.adapter.source_sha,ident["encoder_sha"],ep["source"],PROTOCOL,lane%16])
        path=ROOT/"inputs/memory-teacher-centers"/(key+".npy")
        path.parent.mkdir(parents=True,exist_ok=True)
        if not path.exists():
            delta,_=sequence(group.adapter,ep["causal"],lane=lane%16)
            tmp=path.with_suffix(".part")
            with tmp.open("wb") as out:np.save(out,delta)
            tmp.replace(path)
        delta=np.load(path);keep=ep["valid"]
        for k in fields:fields[k].append(((ep["base"]+delta) if k=="base" else ep[k])[keep])
    paths=common_labels(seed,block)
    fallback=[str(p.parent/"rows.npz") for p in paths if read(p.parent/"identity.json").get("observer_sha")!=group.adapter.source_sha]
    replacements=dict(zip(fallback,reencode(fallback,group,Path(folder)/"BC"),strict=True))
    for p in paths:
        raw=str(p.parent/"rows.npz")
        if raw in replacements:
            with np.load(replacements[raw]) as ar:
                for k in fields:fields[k].append(ar[k][ar["valid"]])
        else:
            with np.load(p) as ar:
                for k in fields:fields[k].append(ar["observed_base" if k=="base" else k])
    return {k:torch.as_tensor(np.concatenate(v),device="cuda") for k,v in fields.items()},signature([*sources,*map(str,paths)])
