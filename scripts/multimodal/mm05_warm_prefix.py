"""Prepare the frozen memory states that later CUR and MEM learners reuse, before their GPU slots are occupied."""
from collections import defaultdict
from pathlib import Path
import os
import tempfile
import time
import numpy as np
import torch

from scripts.multimodal.mm05_common import *
from scripts.multimodal.mm05_data import raw_obs
from scripts.multimodal.mm05_memory import load_adapter
from scripts.multimodal.mm05_policy import Group
from scripts.multimodal.mm05_prefix_cache import canonical,destination
from scripts.multimodal.mm05_rollout import _uncached_prefix
from scripts.multimodal.mm04_de import instruction


def equal(a,b):
    def exact(x,y):
        if torch.is_tensor(x):x=x.cpu().numpy();y=y.cpu().numpy()
        return np.asarray(x).dtype==np.asarray(y).dtype and np.asarray(x).shape==np.asarray(y).shape and np.asarray(x).tobytes()==np.asarray(y).tobytes()
    return a.keys()==b.keys() and all(exact(a[k],b[k]) for k in a)


def arrays(point):
    keys="proprio t image_index image_t rgb depth depth_valid".split()
    if point.get("raw_snapshot_prefix"):
        from scripts.multimodal.mm05_native import read_snapshot
        a=read_snapshot(point["path"])["arrays"]
        return {k:a[k] for k in keys}|{"previous_action":[np.zeros(23,np.float32),*a["action_clipped"]]}
    ep=Path(point["path"]).parent/"episode"
    return {k:np.load(ep/(k+".npy"),mmap_mode="r") for k in [*keys,"previous_action"]}


def one(seed):
    dest=ROOT/f"F/performance/prefix-index/{seed}.json"
    if dest.exists():return read(dest)
    before=time.monotonic();ident=read(ROOT/"A/A0-initial-parent.json")["selected"][str(seed)]
    adapter=ROOT/f"C/{seed}/memory/full.pt"
    grouped=Group(ident,adapter=load_adapter(adapter));grouped.enable_fixed_collection()
    if grouped.fixed is None:raise RuntimeError("Expected verified padded16 graph")
    reference=Group(ident);reference.observer=load_adapter(adapter)
    pts=read(ROOT/"D/bank/ready.json")["points"]
    extra=read(ROOT/"E/withdrawal/ready.json")["points"]
    pts=[p for p in [*pts,*(p for p in extra if p["seed"]==seed)] if p["tick"]]
    by=defaultdict(list)
    for pt in pts:
        key=pt["path"] if pt.get("raw_snapshot_prefix") else str(Path(pt["path"]).parent)
        by[key].append(pt)
    prepared=[];comparisons=[];ticks=0
    with tempfile.TemporaryDirectory(dir=ROOT/"F/performance") as tmp:
        stage=Path(tmp)
        for group_number,items in enumerate(by.values()):
            first=items[0];data=arrays(first);wanted=defaultdict(list)
            for p in items:wanted[p["tick"]].append(p)
            text=instruction(first["side"],first["goal"]);slots=range(6)
            grouped.reset({k:text for k in slots})
            for i in range(max(wanted)):
                o=raw_obs(data,i);grouped.collect_features({k:o for k in slots});ticks+=1
                for p in wanted.get(i+1,()):
                    for k in slots:
                        _,target=destination(grouped,k,p)
                        temp=stage/target.name;torch.save(canonical(grouped,k),temp)
                        prepared.append((target,temp))
                    if len(comparisons)<6 and (p["phase_group"]==3 or p.get("raw_snapshot_prefix")):
                        lane=len(comparisons);reference.reset({lane:text})
                        _uncached_prefix(reference,lane,p)
                        _,target=destination(reference,lane,p)
                        expected=torch.load(stage/target.name,map_location="cpu",weights_only=False)
                        if not equal(canonical(reference,lane),expected):
                            raise ValueError(("single-lane observed and grouped active memory disagree",seed,lane,p["path"]))
                        comparisons.append(dict(slot=lane,start=p["path"],tick=p["tick"]))
        if len(comparisons)!=6:raise RuntimeError("Missing independent slot checks")
        for target,temp in prepared:
            target.parent.mkdir(parents=True,exist_ok=True)
            try:os.link(temp,target)
            except FileExistsError:
                old=torch.load(target,map_location="cpu",weights_only=False)
                new=torch.load(temp,map_location="cpu",weights_only=False)
                if not equal(old,new):raise ValueError(("Changed published prefix",target))
    result=dict(seed=seed,points=len(pts),prepared_slots=len(prepared),prefix_encoder_steps=ticks,
        seconds=time.monotonic()-before,active_and_passive_single_lane_checks=comparisons,
        sampler_updates=0,additional_physical_substeps=0,identity=ident["high_sha"],memory_sha=digest(adapter))
    write(dest,result);return result


if __name__=="__main__":
    gate=read(ROOT/"C/admission.json")
    result=[one(s) for s in SEEDS] if gate["admitted"] else []
    write(ROOT/"F/performance/prefix-index/complete.json",dict(seeds=result,status="ready" if result else "NA"))
