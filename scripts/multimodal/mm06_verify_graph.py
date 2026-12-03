"""Paid-data-free verification of H06 CUDA graph outputs and end-to-end inference time."""
import argparse
import sys
import time
from pathlib import Path
import numpy as np
import torch
from scripts.multimodal.mm05_common import read,write,digest,SEEDS
from scripts.multimodal.mm05_data import raw_obs
from scripts.multimodal.mm06_policy import ROOT,Group06
from scripts.multimodal.mm06_features import manifest
from scripts.multimodal.mm06_fixed_graph import Fixed06

HERE=Path(__file__).resolve().parent
def equal(a,b):
    if torch.is_tensor(a):a=a.contiguous().cpu().numpy()
    if torch.is_tensor(b):b=b.contiguous().cpu().numpy()
    a=np.ascontiguousarray(a);b=np.ascontiguousarray(b)
    return a.dtype==b.dtype and a.shape==b.shape and a.tobytes()==b.tobytes()
def check(seed,width):
    selected=read(ROOT/f"H06-common/{seed}/best.json");parent=Path(selected["path"])
    if digest(parent)!=selected["sha256"]:raise ValueError("H06 parent changed")
    group=Group06(parent);fixed=Fixed06(group)
    eps=[Path(r["path"]) for r in manifest()["episodes"] if r["source"]=="P6-active-look"][:width]
    arrays=[{k:np.load(ep/(k+".npy"),mmap_mode="r") for k in "proprio previous_action t rgb depth depth_valid image_t image_index".split()} for ep in eps]
    keys=[(i*5+1)%16 for i in range(width)]
    texts={k:read(ep/"metadata.json")["task_text"] for k,ep in zip(keys,eps)}
    stream=[{k:raw_obs(a,t-32 if k==keys[-1] and t>=32 else t) for k,a in zip(keys,arrays)} for t in range(80)]
    rng=np.random.default_rng(889+width)
    req=[{k:np.clip(rng.normal(0,.9,9),-1.2,1.2).astype("f") for k in keys} for _ in stream]
    def advance(i,graph):
        if i==32:group.reset({keys[-1]:texts[keys[-1]]})
        f=(fixed.observe if graph else group.observe)(stream[i])
        a=(fixed.action_for if graph else group.action_for)(f,req[i])
        return f,a
    def history():return group.capture()
    group.reset(texts);start=history();f0,a0=advance(0,True);group.restore(start)
    traces=[];states={}
    for i in range(len(stream)):
        traces.append(advance(i,False))
        if i in (7,24,39,63,79):states[i]=history()
    group.restore(start)
    mismatches={}
    for i in range(len(stream)):
        result=advance(i,True)
        for label,pair in zip(("observe","act"),zip(traces[i],result)):
            exp,act=pair
            for k in keys:
                for name in exp[k]:
                    if not equal(exp[k][name],act[k][name]):
                        key=label+"."+name
                        if key not in mismatches:mismatches[key]=dict(tick=i,slot=k,max_abs=float(np.max(np.abs(exp[k][name].astype(float)-act[k][name].astype(float)))))
        if i in states:
            now=history()
            for name,v in states[i].items():
                if name=="abi":continue
                if not equal(v,now[name]):mismatches["history."+name]=dict(tick=i)
            group.restore(now)
    times={False:[],True:[]}
    for order in ((False,True),(True,False),(False,True)):
        for graph in order:
            group.restore(start);torch.cuda.synchronize();t0=time.perf_counter()
            for i in range(len(stream)):advance(i,graph)
            torch.cuda.synchronize();times[graph].append(time.perf_counter()-t0)
    med=[float(np.median(times[k])) for k in (False,True)]
    return dict(seed=seed,width=width,checkpoint_sha256=selected["sha256"],decisions_per_timing_pass=width*len(stream),
        same_source_histories=list(map(str,eps)),exact=not mismatches,mismatches=mismatches,
        eager_s=times[False],graph_s=times[True],speedup=med[0]/med[1],faster=med[1]<med[0])
def main():
    rows=[]
    out=ROOT/"F/performance/graph-readback.json"
    keys=["mm06_fixed_graph.py","mm06_policy.py","mm06_verify_graph.py"]
    source={k:digest(HERE/k) for k in keys}
    for seed in SEEDS:
        for width in (5,6):
            row=check(seed,width);rows.append(row);print(seed,width,row["exact"],row["speedup"],row["mismatches"],flush=True)
            write(out,dict(source=source,rows=rows,approved=False,extra_physics_substeps=0,extra_optimizer_steps=0))
    write(out,dict(source=source,rows=rows,approved=all(r["exact"] and r["faster"] for r in rows),
         extra_physics_substeps=0,extra_optimizer_steps=0,protocol="fixed FP32 padded16 raw RGB-D, text, actual low history, GRU and executor state, projected control and 23 outputs; on/off camera, partial reset, restore, arbitrary boundary proposals"))
if __name__=="__main__":main()

