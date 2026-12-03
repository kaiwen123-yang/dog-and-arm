"""Rung-bounded learner with immutable inference packages and durably acknowledged optimizer checkpoints."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import copy
import json
import os
from pathlib import Path
import random
import time
import numpy as np
import torch
from scripts.mm07 import budget
from scripts.mm07.common import ABI, OLD, ROOT, REG, digest, now, read, write
from scripts.mm07.data import feature_arrays
from scripts.mm07.policy import Actor
from scripts.mm07.sampling import Sampler,cohort

def cpu_copy(x):
    if isinstance(x,torch.Tensor):return x.detach().to("cpu",copy=True)
    if isinstance(x,dict):return {k:cpu_copy(v) for k,v in x.items()}
    if isinstance(x,tuple):return tuple(cpu_copy(y) for y in x)
    if isinstance(x,list):return [cpu_copy(y) for y in x]
    return copy.deepcopy(x)

def persist(path,payload):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name("."+path.name+".partial")
    with tmp.open("wb") as f:
        torch.save(payload,f);f.flush();os.fsync(f.fileno())
    tmp.replace(path)
    d=os.open(path.parent,os.O_RDONLY)
    try:os.fsync(d)
    finally:os.close(d)
    return path

class Saves:
    def __init__(self,folder,committed):
        self.folder=folder;self.durable=committed;self.pending=None;self.pool=ThreadPoolExecutor(1)
        self.last_capture=time.monotonic();self.last_io=0.
    def acknowledge(self,block=False):
        if self.pending:
            u,future=self.pending
            if block or future.done():
                t=time.monotonic();path=future.result()
                self.last_io=time.monotonic()-t
                write(self.folder/"durable.json",dict(update=u,path=str(path),sha256=digest(path),at=now()))
                self.durable=u;self.pending=None
    def checkpoint(self,u,payload,force=False):
        self.acknowledge()
        if self.pending:self.acknowledge(True)
        # Freeze all mutable model, optimizer, RNG and sampler objects on this optimizer boundary.
        cp=cpu_copy(payload)
        self.pending=(u,self.pool.submit(persist,self.folder/f"resume-u{u:07}.pt",cp))
        self.last_capture=time.monotonic()
        if force or u-self.durable>=4096:self.acknowledge(True)
    def finish(self):
        self.acknowledge(True);self.pool.shutdown()

@torch.no_grad()
def offline(net):
    values={}; endpoints=[];dev=sorted((OLD/"A/full-development").glob("*/episode"))
    for ep in dev:
        x,y,valid,ph,_,_=feature_arrays(ep)
        data=torch.as_tensor(x,device=next(net.parameters()).device)[None]
        h,_=net.recurrent(data)
        result=net.decode(h,data)[0,:,0].cpu().numpy()
        error=np.abs(result-y)
        for p in range(12):
            sel=valid & (ph==p)
            if sel.any():values.setdefault(p,[]).append(error[sel])
        endpoints.append(str(ep))
    if not values:raise ValueError("No held-out offline reference trajectories")
    by={str(p):np.concatenate(v).mean(0) for p,v in values.items()}
    scales=np.asarray([.07,.08]+[1]*7)
    key=float(np.mean([np.mean(by[str(k)]/scales) for k in (1,2,3) if str(k) in by]))
    return dict(key_phase_scaled_MAE=key,mean_abs_error_by_phase=by,base_units=["m/s","rad/s"],arm_units="normalized position",sources=endpoints)

def train(family,seed,rung,probe=False,visual=None):
    import signal
    stop=[False]
    for sig in (signal.SIGTERM,signal.SIGINT):signal.signal(sig,lambda *a:stop.__setitem__(0,True))
    torch.set_num_threads(1);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);random.seed(seed)
    if visual:
        from scripts.mm07.visual import materialize
        version,data=materialize(visual,rung)
    else:version,data=cohort(rung)
    mem=[read(ROOT/"data/shards"/k/"ready.json") for k in version["keys"]]
    if probe:mem=[m for m in mem if m["source"]=="teacher"][:4]
    device="cuda";sampler=Sampler(mem,seed,device)
    folder=ROOT/("L0/fit" if probe else f"L2/{family}/{seed}");folder.mkdir(parents=True,exist_ok=True)
    if visual:
        variant=Path(visual).parent.name;folder=ROOT/f"L3/visual/{variant}/{seed}";folder.mkdir(parents=True,exist_ok=True)
    base=dict(abi=ABI,family=family,seed=seed,norm=data["normalizer"],arm_offset=data["arm_offset"],arm_scale=data["arm_scale"],
              data_sha=version["sha"],source_revision=os.environ["MM07_REV"],meaning="training-only complete-history fit probe" if probe else "Oracle plus analytic low",role="O-ANA",
              target_count_per_update=256,joint_delta_bound_normalized=2.0,hold="shared original analytic executor; no added HOLD",formal_judge=REG["formal"]["judge_sha256"])
    if visual:base.update(role="V-ANA",sensor=str(visual),sensor_sha=digest(visual),meaning="onboard recurrent high-level + analytic low")
    net=Actor(family,base["norm"],base["arm_offset"],base["arm_scale"]).to(device)
    opt=torch.optim.AdamW(net.parameters(),lr=3e-4,weight_decay=1e-4,fused=True)
    u=0;dur=folder/"durable.json"
    if dur.exists():
        receipt=read(dur);assert digest(receipt["path"])==receipt["sha256"]
        cp=torch.load(receipt["path"],map_location="cpu",weights_only=False)
        if cp["family"]!=family or cp["seed"]!=seed or cp["source_revision"]!=base["source_revision"]:raise ValueError("Optimizer restore identity changed")
        net.load_state_dict(cp["model"]);opt.load_state_dict(cp["optimizer"]);u=cp["updates"]
        if cp["data_sha"]==version["sha"]:sampler.restore(cp["sampler"])
        torch.set_rng_state(cp["cpu_rng"]);torch.cuda.set_rng_state_all(cp["cuda_rng"])
    if u>=rung:return
    role="probe" if probe else f"oracle-{family}-{seed}"
    if visual:role="visual_updates_total"
    aid=budget.begin(f"fit:{role}:{family}:{seed}:{visual}:{rung}",role);charged=0;room=0;save=Saves(folder,u)
    def package():return base|dict(model=net.state_dict(),updates=u,dataset=version["sha"])
    def full():return package()|dict(optimizer=opt.state_dict(),sampler=sampler.state(),cpu_rng=torch.get_rng_state(),
                  cuda_rng=torch.cuda.get_rng_state_all(),budget_attempt=aid,targets=256*u)
    def deploy():
        path=folder/f"deploy-u{u:07}.pt"
        if not path.exists():persist(path,cpu_copy(package()))
        write(path.with_suffix(".json"),dict(path=str(path),sha256=digest(path),family=family,seed=seed,updates=u,
               data_sha=version["sha"],source_revision=base["source_revision"],abi=ABI,targets=u*256))
        return path
    tim=dict(sample_and_forward_s=0.,backward_optimizer_s=0.,checkpoints_s=0.)
    outstanding=False
    try:
        while u<rung and not stop[0] and not (ROOT/"STOP").exists():
            if not room:
                room=budget.reserve(aid,min(32,rung-u),charged);charged=0
                if room==0:break
            save.acknowledge()
            if u-save.durable>=4096:save.acknowledge(True)
            t=time.perf_counter();loss,count=sampler.loss(net)
            if count!=256 or not torch.isfinite(loss):raise ValueError("Bad supervised update")
            tim["sample_and_forward_s"]+=time.perf_counter()-t;t=time.perf_counter()
            opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            outstanding=True;opt.step();outstanding=False;charged+=1;room-=1;u+=1
            tim["backward_optimizer_s"]+=time.perf_counter()-t
            if u==1 or u%64==0:
                write(folder/"progress.json",dict(at=now(),updates=u,durable=save.durable,valid_targets=u*256,loss=float(loss.detach()),
                      prefix_burn_rows=sampler.burn,rung=rung,cohort=version["sha"],timing=tim,paid_attempt=aid))
            if u%1024==0:deploy()
            if u-save.durable>=4096 or (not save.pending and time.monotonic()-save.last_capture>=600):
                t=time.perf_counter();save.checkpoint(u,full());tim["checkpoints_s"]+=time.perf_counter()-t
        save.checkpoint(u,full(),True);save.finish()
        budget.close(aid,charged,0,"done",f"durable {u}",True);aid=None
        p=deploy()
        if u==rung:
            write(folder/f"rung-{u}.json",dict(at=now(),policy=str(p),sha256=digest(p),updates=u,targets=u*256,data_sha=version["sha"],
              sample_counts={"/".join(map(str,k)):v for k,v in sampler.counts.items()},prefix_burn_rows=sampler.burn,
              source_revision=base["source_revision"],timing=tim,offline=offline(net) if not visual else None))
    except BaseException as e:
        save.finish()
        if aid is not None:budget.close(aid,charged,0,"failed",str(e),False,int(outstanding))
        raise

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("family",choices=list("ABC"));p.add_argument("seed",type=int);p.add_argument("rung",type=int);p.add_argument("--probe",action="store_true")
    a=p.parse_args();train(a.family,a.seed,a.rung,a.probe)
