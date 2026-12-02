"""Recompute frozen MEM action centers from causal histories for identical off-policy actions."""
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
from scripts.multimodal.mm05_common import *
from scripts.multimodal.mm05_data import data
from scripts.multimodal.mm05_rollout import prefix
from scripts.multimodal.mm04_de import instruction


@torch.no_grad()
def sequence(adapter,x,h=None):
    h=torch.zeros(1,1,96,device="cuda") if h is None else h
    result=[]
    for i in range(0,len(x),512):
        inp=torch.as_tensor(x[i:i+512],device="cuda")[None]
        d,h,_,_=adapter(inp,h)
        result.append(d[0].cpu().numpy())
    return np.concatenate(result),h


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
                    if ep not in hidden:
                        p=str(f["teacher_start"][sel[0]])
                        group.reset({0:instruction(str(f["side"][sel[0]]),int(f["goal"][sel[0]]))})
                        if p:prefix(group,0,pts[p])
                        hidden[ep]=group.aug_hidden[:,:1].clone()
                    delta,h=sequence(group.adapter,np.concatenate((raw[sel],nxt[sel[-1]:sel[-1]+1])),hidden[ep])
                    base[sel]+=delta[:-1];nb[sel]+=delta[1:]
                    _,hidden[ep]=sequence(group.adapter,raw[sel],hidden[ep])
                    if f["terminated"][sel[-1]] or f["truncated"][sel[-1]]:hidden.pop(ep,None)
                if existing:
                    dest=output/signature(str(src))[:24];dest.mkdir(exist_ok=True)
                    target=dest/"rows.npz"
                    if not target.exists():
                        ar={k:f[k] for k in f.files};ar.update(base=base,next_base=nb)
                        np.savez_compressed(target,**ar)
                    meta=read(src.parent/"identity.json")
                    write(dest/"identity.json",meta|dict(reencoded=str(src),frozen_adapter=True))
                    made[str(src)]=str(target)
    return [made[str(p)] for p in paths]


def adapted_bc(ident,seed,block,group,folder):
    fields={k:[] for k in ("state","base","label")}
    for ep in data(ident,seed):
        delta,_=sequence(group.adapter,ep["causal"]);keep=ep["valid"]
        for k in fields:fields[k].append(((ep["base"]+delta) if k=="base" else ep[k])[keep])
    base=ROOT/f"D/main/M05-BC/{seed}/block{min(block-1,2)}"
    paths=sorted(base.glob("rollouts/*/rows.npz"))
    for p in reencode(paths,group,Path(folder)/"BC"):
        with np.load(p) as ar:
            for k in fields:fields[k].append(ar[k][ar["valid"]])
    return {k:torch.as_tensor(np.concatenate(v),device="cuda") for k,v in fields.items()}
