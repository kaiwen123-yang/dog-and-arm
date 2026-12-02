"""Reuse exact causal history at immutable starts. The executing low and later online actor do not generate this stored prefix."""
from functools import lru_cache
import fcntl
import os
from pathlib import Path
import numpy as np
import torch
from scripts.multimodal.mm05_common import ROOT,REPO,PROTOCOL,digest,signature


def capture_slot(group,k):
    fields=("hist","prev","fresh","visual","text","hidden","aug_hidden","timing")
    if group.observer is not None:fields+=("observer_hidden","observer_valid")
    return {name:(x[:,k:k+1].detach().cpu().clone() if name in ("hidden","aug_hidden","observer_hidden")
            else x[k:k+1].detach().cpu().clone() if torch.is_tensor(x) else x[k:k+1].copy())
        for name in fields for x in [getattr(group,name)]}


def canonical(group,k):
    p=capture_slot(group,k)
    if group.observer is not None:
        p["memory"]=p.pop("observer_hidden");p.pop("observer_valid");p.pop("aug_hidden")
    elif group.adapter is not None:p["memory"]=p.pop("aug_hidden")
    return p


def restore_slot(group,k,pack):
    for name,value in pack.items():
        if name=="memory":
            name="aug_hidden" if group.adapter is not None else "observer_hidden"
        dst=getattr(group,name)
        if name in ("hidden","aug_hidden","observer_hidden"):dst[:,k:k+1].copy_(value)
        elif torch.is_tensor(dst):dst[k:k+1].copy_(value)
        else:dst[k:k+1]=value
    if group.observer is not None:group.observer_valid[k]=True


@lru_cache(maxsize=1)
def numerical_contract():
    import inspect
    from scripts.multimodal.mm05_rollout import _uncached_prefix
    from scripts.multimodal.mm05_policy import Group
    from scripts.multimodal.mm05_data import raw_obs
    from scripts.multimodal.mm05_memory import Adapter
    from scripts.multimodal.mm04_c import encode_input
    # Filename layout, admission policy and episode I/O do not change the causal state.
    return signature([torch.__version__,torch.version.cuda,*[inspect.getsource(f) for f in
        (_uncached_prefix,raw_obs,Group.reset,Group.observe,Adapter.forward,encode_input,canonical,restore_slot)],
        digest(REPO/"learning/multimodal/mm03_task.py"),digest(REPO/"learning/multimodal/actor.py")])


def version_for(ident,memory_sha):
    return signature(["mm05-causal-state-v3",PROTOCOL,ident["high_sha"],ident["encoder_sha"],memory_sha,numerical_contract()])


def destination(group,k,point):
    if not hasattr(group,"prefix_cache"):
        ident=group.id
        memory=group.adapter if group.adapter is not None else group.observer
        if memory is not None and not hasattr(memory,"source_sha"):raise ValueError("Unidentified frozen memory")
        # Normalization, text and vision are inside the immutable high; the input includes the actual previous 23 actions.
        group.prefix_version=version_for(ident,getattr(memory,"source_sha",None))
        group.prefix_cache={}
    p=Path(point["path"]);actual=p if p.is_file() else p.parent/"episode/t.npy"
    st=actual.stat();key=(str(actual),st.st_size,st.st_mtime_ns,point["tick"],point["scene"],point["side"],point["goal"],k)
    return key,ROOT/"inputs/causal-prefix"/group.prefix_version/(signature(key)+".pt")


def cached_prefix(group,k,point,build):
    if point["tick"]==0:return
    key,dest=destination(group,k,point)
    memory=group.prefix_cache
    if key not in memory:
        dest.parent.mkdir(exist_ok=True,parents=True)
        with dest.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            if not dest.is_file():
                build(group,k,point)
                part=dest.with_suffix(f".{os.getpid()}.part")
                torch.save(canonical(group,k),part);part.replace(dest)
            memory[key]=torch.load(dest,map_location="cpu",weights_only=False)
    restore_slot(group,k,memory[key])
