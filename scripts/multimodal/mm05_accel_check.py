"""Compare FP32 padded inference and true causal restoration using paid observations only."""
from pathlib import Path
import time
import numpy as np
import torch
from scripts.multimodal.mm04_de import instruction
from scripts.multimodal.mm04_de_learning import Residual
from scripts.multimodal.mm05_common import *
from scripts.multimodal.mm05_policy import Group
from scripts.multimodal.mm05_data import raw_obs
from scripts.multimodal.mm05_rollout import act
from scripts.multimodal.mm05_memory import load_adapter
from scripts.multimodal.mm05_task_graph import FixedTask


def bits(a):
    if torch.is_tensor(a):a=a.detach().cpu().numpy()
    v=np.asarray(a)
    return v.dtype.str,v.shape,v.tobytes()


def validate(seed,mem,low=None,observer=False):
    base=read(ROOT/"A/A0-initial-parent.json")["selected"][str(seed)]
    if low:base=identity(Path(base["high"]),Path(low),base["high_kind"])
    def group():return Group(base,adapter=load_adapter(ROOT/f"C/{seed}/memory/full.pt") if mem else None)
    ref=group();opt=group()
    if observer:
        ref.observer=load_adapter(ROOT/f"C/{seed}/memory/full.pt")
        opt.observer=load_adapter(ROOT/f"C/{seed}/memory/full.pt")
    fast=FixedTask(opt)
    deployed=Group(base,adapter=load_adapter(ROOT/f"C/{seed}/memory/full.pt")) if observer else None
    baseline=Group(base) if observer else None
    cp=torch.load(ROOT/f"D/starter/M05-starter/{seed}/block1/full.pt",map_location="cpu",weights_only=False)
    actor=Residual(ref.dim).cuda().eval();actor.load_state_dict(cp["actor_weights"])
    arrays=[]
    for s,g in TASKS:
        ep=ROOT/f"D/bank/tr_nominal-{s}{g}/episode"
        arrays.append({k:np.load(ep/(k+".npy"),mmap_mode="r") for k in "t proprio previous_action image_index image_t rgb depth depth_valid".split()})
    slot=[0,2,4,6,8,11]
    texts={k:instruction(*TASKS[j%4]) for j,k in enumerate(slot)}
    ref.reset(texts);opt.reset(texts)
    if deployed:deployed.reset(texts);baseline.reset(texts)
    sequence_rows=[];sequence_centers=[]
    a_rng,b_rng=np.random.default_rng(seed),np.random.default_rng(seed)
    reference_s=optimized_s=0.;valid=0
    for tick in range(100):
        lanes=slot[:3] if tick%7 in (0,1) else slot
        obs={k:raw_obs(arrays[j%4],tick) for j,k in enumerate(lanes)}
        def eager():
            features=ref.observe(obs)
            return features,act(ref,features,lanes,a_rng,tick%2==0,actor)
        def graph():
            features=fast.observe(obs)
            return features,fast.act(features,lanes,b_rng,tick%2==0,actor)
        results={}
        for name,fun in ([("ref",eager),("opt",graph)] if tick%2 else [("opt",graph),("ref",eager)]):
            start=time.perf_counter();results[name]=fun();torch.cuda.synchronize();dt=time.perf_counter()-start
            if tick>=5:
                if name=="ref":reference_s+=dt
                else:optimized_s+=dt
        if deployed:
            dep=deployed.observe(obs);plain=baseline.observe(obs)
            for lane in lanes:
                assert bits(results["opt"][0][lane]["observed_base"])==bits(dep[lane]["base"])
                assert bits(results["ref"][0][lane]["action"])==bits(plain[lane]["action"])
            sequence_rows.append(plain[0]["causal"]);sequence_centers.append((plain[0]["base"],dep[0]["base"]))
        for k in lanes:
            for packet,fields in ((0,("state","base","low_features150","causal")),(1,("high_request_raw","act","action"))):
                for field in fields:
                    a=results["ref"][packet][k][field];b=results["opt"][packet][k][field]
                    if bits(a)!=bits(b):
                        raise ValueError((seed,mem,tick,k,field,float(np.abs(a-b).max())))
            valid+=1
        if tick%13==0:
            a,b=ref.capture(),opt.capture()
            if any(bits(a[x])!=bits(b[x]) for x in a):raise ValueError(("history",tick,[x for x in a if bits(a[x])!=bits(b[x])]))
    if observer:
        from scripts.multimodal.mm05_reencode import sequence
        increments,_=sequence(deployed.adapter,np.asarray(sequence_rows),lane=0)
        assert all(bits(a+x)==bits(b) for x,(a,b) in zip(increments,sequence_centers,strict=True))
    return dict(seed=seed,memory=mem,passive_memory=observer,low_sha=base["actuation_low_sha"],decisions_compared=valid,
        reference_s=reference_s,optimized_s=optimized_s,component_speedup=reference_s/optimized_s,exact=True)


if __name__=="__main__":
    checks=[validate(s,m) for s in SEEDS for m in (False,True)]
    # A1 can select a trained LowResidual at block 1. Freeze the actual native finalist-in-training for this parity check.
    checkpoint=ROOT/"B/L05-PPO/1701/block1/full.pt"
    frozen=ROOT/"F/performance/low-for-graph-check.pt"
    import os
    if not frozen.exists():os.link(checkpoint,frozen)
    checks.extend(validate(1701,m,frozen) for m in (False,True))
    checks.extend(validate(s,False,observer=True) for s in SEEDS)
    receipt=dict(cases=checks,paid_physics_substeps=0,paid_optimizer_updates=0,
        protocol=PROTOCOL,source=digest(REPO/"scripts/multimodal/mm05_task_graph.py"))
    write(ROOT/"F/performance/mm05-fixed-task.json",receipt)
    print([(r["seed"],r["memory"],round(r["component_speedup"],2)) for r in checks],flush=True)
