"""Matched low BC and native on-policy PPO with exact per-version student quotas."""
import argparse
import hashlib
import os
import select
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch
from torch.nn import functional as F
from torch.distributions import Normal

from scripts.multimodal.mm03_a_train import save
from scripts.multimodal.mm03_c_native import send, receive
from scripts.multimodal.mm04_b_gate import stats
from scripts.multimodal.mm05_common import *
from scripts.multimodal.mm05_policy import LowResidual,load_low,precision

ROLLOUT=8192
BATCHES=128


class LowPool:
    def __init__(self,count):
        self.graph=None
        self.children=[subprocess.Popen([str(REPO/".venv/bin/python"),"-u","-m","scripts.multimodal.mm05_low_native"],
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,cwd=REPO) for _ in range(count)]

    def close(self):
        for p in self.children:
            if p.poll() is None:
                try:send(p.stdin,None)
                except BrokenPipeError:pass
        for p in self.children:p.wait()

    @torch.no_grad()
    def episodes(self,model,jobs,sample):
        pending=set(jobs)
        values={k:[] for k in jobs}
        for k,j in jobs.items():send(self.children[k].stdin,j)
        rng={k:np.random.default_rng(j["seed"]) for k,j in jobs.items()}
        while pending:
            queries={}
            # A native world constructing a contact prefix does not stall its neighbors.
            streams={self.children[k].stdout:k for k in pending}
            ready=select.select(list(streams),[],[])[0]
            for k in sorted(streams[f] for f in ready):
                code,*args=receive(self.children[k].stdout)
                if code=="action":queries[k]=args
                else:
                    data,stat=args
                    if values[k]:
                        data["old_logp"],data["value"]=np.array(values[k],np.float32).T
                        if len(data["value"])!=len(data["substeps"]):raise ValueError("PPO behavior records misaligned")
                        nxt=pad_parts(model,{k:(data["next_features"][-1],data["next_command"][-1])})[2][k]
                        data["next_value"]=np.r_[data["value"][1:],float(nxt.cpu())].astype("f")
                    pending.remove(k)
                    yield k,data,stat
            if not queries:continue
            noise=np.zeros((16,16),np.float32)
            if sample:
                for k in queries:noise[k]=rng[k].standard_normal(16)
            from scripts.multimodal.mm05_low_graph import FixedLow
            if self.graph is None or self.graph.model is not model:self.graph=FixedLow(model)
            flat=self.graph(queries,noise)
            for k in queries:
                send(self.children[k].stdin,(flat[k,:16],flat[k,16:32]))
                values[k].append(flat[k,32:34].copy())


def pad_parts(model,queries):
    x=np.zeros((16,150),np.float32);c=np.zeros((16,2),np.float32)
    for k,(xx,cc) in queries.items():x[k]=xx;c[k]=cc
    dev=model.bound.device
    return model.parts(torch.as_tensor(x,device=dev),torch.as_tensor(c,device=dev))


def reference():
    """Original v2.1 membership plus original training door motion, contact, release and withdrawal."""
    x=[];c=[];y=[];members=[]
    for i in read(PREV/"inputs/b-common-ready.json")["indices"]:
        f=PREV/f"B/reference-v2.1/{i:02d}/transitions.npz"
        with np.load(f) as t:
            if len(t.get("features",[])):
                x.append(t["features"]);c.append(t["command"]);y.append(t["teacher"]);members.append([str(f),digest(f)])
    from numpy.lib.stride_tricks import sliding_window_view
    for side,goal in TASKS:
        p=next((LEGACY/"B/teachers").glob(f"teacher_26112600_tr_nominal_{side}{goal}/episode"))
        m=read(p/"metadata.json")
        if m["split"]!="train" or not m["success"]:raise ValueError(str(p))
        action=np.load(p/"action_clipped.npy")
        obs=np.load(p/"proprio.npy")[:-1];prev=np.load(p/"previous_action.npy")[:-1]
        def means(a):return sliding_window_view(np.concatenate(([a[0]]*9,a)),10,axis=0).mean(-1)
        fields=np.concatenate([obs,means(obs),prev,means(prev)],1)
        req=np.load(p/"expert_request.npy")
        keep=np.load(p/"expert_label_valid.npy").astype(bool)
        x.append(fields[keep]);c.append(req[keep]);y.append(action[keep,:16])
        members.append([str(p),digest(p/"action_clipped.npy")])
    return [torch.tensor(np.concatenate(xx),device="cuda",dtype=torch.float32) for xx in (x,c,y)],members


def get_model(parent,data):
    m=LowResidual(load_low(parent,"cuda")).cuda()
    x,c,y=data
    with torch.no_grad():
        error=torch.cat([(m.base(x[i:i+1024],c[i:i+1024])-y[i:i+1024]).abs() for i in range(0,len(y),1024)])
        m.bound.copy_(torch.quantile(error,.95,dim=0).clamp(.01,.10))
    return m


def supervised(m,opt,data,rng,n):
    for _ in range(n):
        i=torch.randint(len(data[0]),(256,),device="cuda",generator=rng)
        x,c,y=[t[i] for t in data]
        b,mu,_=m.parts(x,c)
        loss=F.smooth_l1_loss((b+m.bound*mu.tanh()).clamp(-1,1)/m.bound,y/m.bound)
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()


def ppo(m,opt,data,rng):
    x,c,z,old,adv,ret=[torch.tensor(data[k],device="cuda") for k in ("features","command","latent","old_logp","adv","ret")]
    adv=(adv-adv.mean())/(adv.std()+1e-6)
    for _ in range(4):
        for i in torch.randperm(len(x),device="cuda",generator=rng).chunk(8):
            _,mu,v=m.parts(x[i],c[i])
            d=Normal(mu,m.log_std.exp())
            ratio=(d.log_prob(z[i]).sum(1)-old[i]).exp()
            loss=-torch.minimum(ratio*adv[i],ratio.clamp(.8,1.2)*adv[i]).mean()+.5*F.mse_loss(v,ret[i])
            opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),.5);opt.step()
            with torch.no_grad():m.log_std.clamp_(-4.5,-2.)


def collect(pool,m,folder,seed,block,it,sample):
    folder.mkdir(parents=True,exist_ok=True)
    completed=serial=0; summary=[]; pieces=[]
    while completed<ROLLOUT:
        n=min(len(pool.children),ROLLOUT-completed)
        limits=np.full(n,min(1500,(ROLLOUT-completed)//n),int)
        if limits[0]<1500:limits[:(ROLLOUT-completed)%n]+=1
        jobs={}
        for k,limit in enumerate(limits):
            jseed=seed+1000003*block+19997*it+53*serial
            index=int(np.random.default_rng(jseed).integers(40))
            jobs[k]=dict(index=index,limit=int(limit),seed=jseed,split="train",id=serial)
            serial+=1
        results={}
        missing={}
        for k,j in jobs.items():
            p=folder/f"episode{j['id']:04d}"
            if (p/"result.json").exists():
                with np.load(p/"data.npz") as f:results[k]=(dict(f),read(p/"result.json"))
            else:missing[k]=j
        for k,data,s in pool.episodes(m,missing,sample):
            j=jobs[k];dest=folder/f"episode{j['id']:04d}";dest.mkdir(exist_ok=True)
            s.update(draw_seed=j["seed"],limit=j["limit"],sampler_serial=j["id"])
            if data:
                if not np.all((data["substeps"]>=1)&(data["substeps"]<=10)):raise ValueError("Lost native substep")
                adv=gae(data["reward"],data["value"],data["next_value"],data["substeps"],data["terminated"],data["truncated"])
                data.update(adv=adv,ret=adv+data["value"])
            with (dest/"rows.part").open("wb") as f:np.savez_compressed(f,**data)
            (dest/"rows.part").replace(dest/"data.npz");write(dest/"result.json",s)
            results[k]=data,s
        for k in sorted(results):
            data,s=results[k];summary.append(s);completed+=s["active"]
            if s["active"]:pieces.append(data)
    if completed!=ROLLOUT:raise ValueError(completed)
    data={k:np.concatenate([p[k] for p in pieces]) for k in pieces[0]}
    counts=dict(student=completed,physics=sum(s["physics_steps"] for s in summary),
        student_substeps=int(data["substeps"].sum()),teacher_prefix=sum(s["prefix"] for s in summary),
        short_terminals=int(((data["substeps"]<10)&data["terminated"]).sum()),
        terminated=int(data["terminated"].sum()),truncated=int(data["truncated"].sum()),episodes=len(summary))
    return data,counts


def checkpoint(path,m,opt,rng,parent,seed,method,block,it,totals):
    save(path,dict(schema="MM05-L16",model=m.state_dict(),parent=str(parent),parent_sha=digest(parent),
       optimizer=opt.state_dict(),draw=rng.get_state(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(),
       method=method,seed=seed,block=block,iteration=it,paid=totals,retained=totals,rolled_back=0,
       remaining_UTD_credit=0,unconsumed_queue_ids=[],PPO_pending=[],environment="closed after true terminal or explicit truncated endpoint",
       behavior_protocol=PROTOCOL))


def train(seed,method,block):
    precision();torch.manual_seed(seed)
    ident=read(ROOT/"A/A0-initial-parent.json")["selected"][str(seed)]
    parent=Path(ident["low"]);root=ROOT/f"B/{method}/{seed}";folder=root/f"block{block}"
    folder.mkdir(parents=True,exist_ok=True)
    data,members=reference();m=get_model(parent,data)
    opt=torch.optim.Adam([p for p in m.parameters() if p.requires_grad],lr=3e-5)
    rng=torch.Generator(device="cuda").manual_seed(seed)
    conf=dict(parent=str(parent),parent_sha=digest(parent),members=members,bounds=m.bound.tolist(),lr=3e-5,
        reward="MM04 v2.1 rates * substeps/10 minus 2 once per physical failure",local_window="30s truncated when no physical failure",
        behavior="frozen parent + bounded residual, no entropy bonus, Gaussian latent",protocol=PROTOCOL)
    write(folder/"config.json",conf)
    sample=method=="L05-PPO"
    full=folder/"full.pt"
    prior=full if full.is_file() else (root/"block1/full.pt" if block==2 else None)
    it=0;totals=dict(student=0,physics=0,student_substeps=0,teacher_prefix=0,short_terminals=0,terminated=0,truncated=0,episodes=0,bc=0,ppo=0)
    if prior:
        cp=torch.load(prior,map_location="cpu",weights_only=False)
        if cp["parent_sha"]!=digest(parent):raise ValueError("Cannot resume a different low parent")
        m.load_state_dict(cp["model"]);opt.load_state_dict(cp["optimizer"]);rng.set_state(cp["draw"]);torch.set_rng_state(cp["torch_rng"]);torch.cuda.set_rng_state(cp["cuda_rng"])
        if prior==full:it=cp["iteration"];totals=cp["paid"]
    if not full.exists():checkpoint(full,m,opt,rng,parent,seed,method,block,0,totals)
    pool=LowPool(3)
    try:
        for iteration in range(it,BATCHES):
            dest=folder/f"rollout{iteration:03d}"
            d,c=collect(pool,m,dest,seed,block,iteration,sample)
            from scripts.multimodal.mm05_slots import native_low_update
            with native_low_update():
                if sample:ppo(m,opt,d,rng)
                supervised(m,opt,data,rng,8)
            for k,v in c.items():totals[k]+=v
            totals["bc"]+=8;totals["ppo"]+=32*int(sample)
            checkpoint(full,m,opt,rng,parent,seed,method,block,iteration+1,totals)
            write(folder/"progress.json",dict(iteration=iteration+1,seed=seed,method=method,paid=totals,workers=3))
            write(dest/"consumed.json",dict(version=iteration,students=8192,bc=8,ppo=32*int(sample)))
            # Keep every native sample, same-version log probability and terminal observation on D54.
        for begin in range(0,40,3):
            jobs={k:dict(index=i,seed=seed+i,limit=1500,split="dev") for k,i in enumerate(range(begin,min(begin+3,40)))
                  if not (folder/f"development/{i:02d}/result.json").exists()}
            for k,d,summary in pool.episodes(m,jobs,False):
                path=folder/f"development/{jobs[k]['index']:02d}";path.mkdir(parents=True,exist_ok=True)
                np.savez_compressed(path/"transitions.npz",**{t:d[t] for t in ("command","substeps","velocity") if t in d})
                write(path/"result.json",summary)
        write(folder/"result.json",dict(seed=seed,method=method,block=block,paid=totals,checkpoint=str(full),
             sha256=digest(full),development=stats(folder/"development")))
    finally:pool.close()


if __name__=="__main__":
    train(int(sys.argv[1]),sys.argv[2],int(sys.argv[3]))
