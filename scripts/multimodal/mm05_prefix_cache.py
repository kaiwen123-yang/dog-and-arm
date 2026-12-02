"""Reuse the exact pre-action causal history of immutable curriculum starts."""
from pathlib import Path
import fcntl
import os
import numpy as np
import torch

from scripts.multimodal.mm05_common import ROOT,REPO,PROTOCOL,digest,signature

def capture_slot(group,k):
    names=("hist","prev","fresh","visual","text","hidden","aug_hidden","timing")
    if group.observer is not None:names+=("observer_hidden","observer_valid")
    return {name:(x[:,k:k+1].detach().cpu().clone() if name in ("hidden","aug_hidden","observer_hidden")
            else x[k:k+1].detach().cpu().clone() if torch.is_tensor(x) else x[k:k+1].copy())
        for name in names for x in [getattr(group,name)]}

def restore_slot(group,k,pack):
    for name,value in pack.items():
        dst=getattr(group,name)
        if name in ("hidden","aug_hidden","observer_hidden"):dst[:,k:k+1].copy_(value)
        elif torch.is_tensor(dst):dst[k:k+1].copy_(value)
        else:dst[k:k+1]=value

def cached_prefix(group,k,point,build):
    if point["tick"]==0:return
    if not hasattr(group,"prefix_cache"):
        ident=group.id
        adapter=group.adapter
        if adapter is not None and not hasattr(adapter,"source_sha"):
            return build(group,k,point)
        group.prefix_version=signature([PROTOCOL,ident["high_sha"],ident["encoder_sha"],ident["normalization_sha"],
            getattr(adapter,"source_sha",None),getattr(group.observer,"source_sha",None),digest(REPO/"scripts/multimodal/mm05_policy.py"),
            digest(REPO/"scripts/multimodal/mm05_rollout.py"),digest(REPO/"scripts/multimodal/mm05_prefix_cache.py")])
        group.prefix_cache={}
    p=Path(point["path"])
    # Some read-only archive reencoders supply the actual episode and tick without a separate pkl.
    actual=p if p.is_file() else p.parent/"episode/t.npy"
    st=actual.stat()
    key=(str(actual),st.st_size,st.st_mtime_ns,point["tick"],point["scene"],point["side"],point["goal"],k)
    memory=group.prefix_cache
    if key not in memory:
        folder=ROOT/"inputs/causal-prefix"/group.prefix_version
        folder.mkdir(exist_ok=True,parents=True)
        dest=folder/(signature(key)+".pt")
        with dest.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            if not dest.is_file():
                build(group,k,point)
                part=dest.with_suffix(f".{os.getpid()}.part")
                torch.save(capture_slot(group,k),part);part.replace(dest)
            memory[key]=torch.load(dest,map_location="cpu",weights_only=False)
    restore_slot(group,k,memory[key])
