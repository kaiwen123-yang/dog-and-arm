"""Home-anchored L16, frozen paired estimator and genuine native on-policy PPO."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import contextmanager, nullcontext
import threading
import time
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.distributions import Normal

from learning.multimodal.mm03_low import LowPolicy
from scripts.multimodal.mm03_a_train import save, write_json

SEEDS=(1701,1702,1703)
ROLLOUT=8192
BUDGET=1048576
ROOT=Path(__file__).resolve().parents[2]


class HomeLow(nn.Module):
    def __init__(self):
        super().__init__()
        self.est=nn.Sequential(nn.Linear(150,64),nn.Tanh(),nn.Linear(64,6))
        self.ctrl=nn.Sequential(nn.Linear(158,96),nn.Tanh(),nn.Linear(96,64),nn.Tanh(),nn.Linear(64,16))
        self.value=nn.Sequential(nn.Linear(158,96),nn.Tanh(),nn.Linear(96,1))
        self.log_std=nn.Parameter(torch.full((16,),-2.5))
        self.register_buffer("mean",torch.zeros(150))
        self.register_buffer("std",torch.ones(150))
        self.register_buffer("home",torch.zeros(12))
        self.register_buffer("bound",torch.ones(16))
        self.register_buffer("velocity_units",torch.tensor([.07,.10]))

    def outputs(self,x,cmd):
        obs=((x-self.mean)/self.std).clamp(-8,8)
        state=self.est(obs)
        inputs=torch.cat((obs,cmd/self.velocity_units,state[:,:2].detach(),state[:,2:].detach().sigmoid()),-1)
        return self.ctrl(inputs),self.value(inputs).squeeze(-1),state

    def actual(self,latent):
        residual=latent.tanh()*self.bound
        return torch.cat((self.home+residual[:,:12],residual[:,12:]),-1).clamp(-1,1)

    def forward(self,history,previous,command):
        x=LowPolicy.features(history,previous)
        return self.actual(self.outputs(x,command)[0])

    @classmethod
    def load(cls,path,device="cpu"):
        data=torch.load(path,map_location=device,weights_only=False)
        model=cls().to(device)
        model.load_state_dict(data["model"])
        return model.eval()


def training_data(root,device,method):
    if method=="warm":
        jobs=[root/"B"/"reference"/"train"/f"{i:02d}" for i in range(40)]
    else:
        contract=json.loads((root/"inputs/b-common-ready.json").read_text())
        if contract["version"]!="v2.1" or len(set(contract["indices"]))!=16:
            raise ValueError("Expected the frozen v2.1 reference membership")
        jobs=[root/"B"/"reference-v2.1"/f"{i:02d}" for i in contract["indices"]]
    data=[]
    identity=[]
    for j in jobs:
        meta=json.loads((j/"result.json").read_text())
        identity.append((j.name,meta["physics_steps"],meta["failure"]))
        with np.load(j/"transitions.npz") as f:
            if not meta["active"]: continue
            n=len(f["velocity"])-(1 if meta["failure"] else 0)
            if n<1: continue
            data.append({k:f[k][:n] for k in ("features","command","teacher","velocity","load","load_mask")})
            home=f["home"]
    if not data: raise ValueError("No physical reference decisions")
    return {k:torch.tensor(np.concatenate([d[k] for d in data]),device=device) for k in data[0]},home,identity


def supervised(model,opt,data,draw,learn_est):
    i=torch.randint(len(data["features"]),(256,),device="cuda",generator=draw)
    mu,_,est=model.outputs(data["features"][i],data["command"][i])
    control=F.smooth_l1_loss((model.actual(mu)-data["teacher"][i])/model.bound,torch.zeros_like(mu))
    vel=F.smooth_l1_loss(est[:,:2], data["velocity"][i]/model.velocity_units)
    support=F.binary_cross_entropy_with_logits(est[:,2:],data["load"][i],reduction="none").mean(-1)
    mask=data["load_mask"][i]
    support=(support*mask).sum()/mask.sum().clamp_min(1)
    loss=control+.5*(vel+support) if learn_est else control
    if not torch.isfinite(loss): raise FloatingPointError("Nonfinite low-level BC loss")
    opt.zero_grad(set_to_none=True)
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(),1.)
    opt.step()
    return [float(v.detach()) for v in (control,vel,support)]


def save_checkpoint(path,model,opt,draw,step,seed,method,block,identity,**extra):
    save(path,dict(schema="MM04-home-L16-v1",seed=seed,method=method,block=block,bc_updates=step,
                   model=model.state_dict(),optimizer=opt.state_dict(),draw=draw.get_state(),
                   reference_membership=identity,**extra))


def native_job(args,net,folder,index,split,random_seed,stochastic,policy=None):
    if (folder/"result.json").exists(): return
    folder.mkdir(parents=True,exist_ok=True)
    if policy is None:
        policy=folder/"policy.npz"
        np.savez(policy,**{k:v.detach().cpu().numpy() for k,v in net.state_dict().items()})
    subprocess.run([str(args.native),"-m","scripts.multimodal.mm04_b_native","--root",str(args.root),
                    "--index",str(index),"--split",split,"--policy",str(policy),
                    "--output",str(folder),"--draw-seed",str(random_seed)]+(["--sample"] if stochastic else []),
                   cwd=ROOT,check=True)


class NativeWorkers:
    """Each coordinator thread owns one stdin/stdout native interpreter until block yield."""
    def __init__(self,args):
        self.args=args
        self.job=os.environ.get("MM04_JOB_NAME")
        self.first_iteration=True
        self.create_pool(args.workers)
        self.acknowledge(None,"startup")

    def create_pool(self,width):
        self.width=width
        self.local=threading.local()
        self.processes=[]
        self.pool=ThreadPoolExecutor(max_workers=width)

    def acknowledge(self,iteration,state,request=None):
        if not self.job: return
        path=self.args.root/"F/worker-acks"/(self.job+".json")
        path.parent.mkdir(parents=True,exist_ok=True)
        wrapper=os.getppid()
        write_json(path,dict(job=self.job,workers=self.width,iteration=iteration,state=state,
            pid=os.getpid(),pid_stamp=Path("/proc/self/stat").read_text().split()[21],
            wrapper_pid=wrapper,wrapper_pid_stamp=Path(f"/proc/{wrapper}/stat").read_text().split()[21],
            request=request,wall_ns=time.time_ns()))

    def boundary(self,folder,iteration):
        if not self.job: return
        path=self.args.root/"F/worker-targets"/(self.job+".json")
        try:
            request=json.loads(path.read_text()) if path.is_file() else None
            desired=request["workers"] if request is not None else self.args.workers
            if type(desired) is not int or not 1<=desired<=16:
                raise ValueError("Expected integer native worker count in [1,16]")
        except (KeyError,TypeError,ValueError) as error:
            self.acknowledge(iteration,"invalid_target",dict(error=str(error)))
            return
        partial=self.first_iteration and any((folder/"episodes").glob(f"it{iteration:03d}_*/result.json"))
        self.first_iteration=False
        if partial and desired!=self.width:
            self.acknowledge(iteration,"finish_restored_iteration",request)
            return
        if desired!=self.width:
            # All futures from the previous policy have settled. Old native
            # interpreters receive EOF and exit before the shrink is acknowledged.
            self.close()
            self.create_pool(desired)
        self.acknowledge(iteration,"collection",request)

    def collect(self,request):
        if (Path(request["out"])/"result.json").is_file():
            return
        p=getattr(self.local,"child",None)
        if p is None:
            p=subprocess.Popen([str(self.args.native),"-u","-m","scripts.multimodal.mm04_b_native","--serve"],
                stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,bufsize=1,cwd=ROOT)
            self.local.child=p
            self.processes.append(p)
        p.stdin.write(json.dumps(request)+"\n")
        p.stdin.flush()
        line=p.stdout.readline()
        if not line or json.loads(line)!={"ok":True,"episode":request["seed"]}:
            raise RuntimeError(f"Native collector lost receipt for {request['out']}; exit={p.poll()}")

    def close(self):
        self.pool.shutdown(wait=True)
        for p in self.processes:
            p.stdin.close()
        for p in self.processes:
            status=p.wait()
            p.stdout.close()
            if status: raise RuntimeError(f"Native collector exited {status}")


@contextmanager
def native_workers(args):
    workers=NativeWorkers(args)
    try:
        yield workers
    finally:
        workers.close()


def native_rolls(args,model,folder,it,spent,workers):
    records={}
    rows=episode=reserved=0
    pending={}
    peak=0
    sample=args.method=="L-PPO"
    policy=folder/f"collector-{it:03d}.npz"
    # New and restored iterations load exactly the policy at their last paid checkpoint.
    np.savez(policy,**{k:v.detach().cpu().numpy() for k,v in model.state_dict().items()})
    started=time.monotonic()
    while True:
        while len(pending)<workers.width and rows+1500*len(pending)<ROLLOUT:
            seed=args.seed+it*2003+episode*373+args.block*100003
            index=int(np.random.default_rng(seed).integers(40))
            reserve=6000 if index//8 in (3,4) else 1500
            if spent+reserved+reserve>BUDGET: break
            out=folder/"episodes"/f"it{it:03d}_{episode:05d}"
            req=dict(root=str(args.root),out=str(out),index=index,policy=str(policy),seed=seed,sample=sample)
            pending[workers.pool.submit(workers.collect,req)]=(episode,out,reserve)
            reserved+=reserve
            episode+=1
        if not pending: break
        peak=max(peak,len(pending))
        done,_=wait(pending,return_when=FIRST_COMPLETED)
        for future in done:
            number,out,reserve=pending.pop(future)
            future.result()
            reserved-=reserve
            receipt=json.loads((out/"result.json").read_text())
            paid=receipt["active"]+receipt["prefix"]
            if paid>reserve: raise ValueError("B trajectory exceeded its reservation")
            spent+=paid
            if not receipt["active"]: continue
            n=receipt.get("valid_student_transitions")
            # Old checkpoints retain full buffers. Legacy L-BC needs only
            # the substep denominator, and no training array gets loaded twice.
            if n is None or (sample and n):
                with np.load(out/"transitions.npz") as f:
                    if n is None: n=int(np.count_nonzero(f["substeps"]==10))
                    if sample and n:
                        records[number]={k:f[k][:n] for k in ("features","command","latent","reward")}
            rows+=n
    wall=time.monotonic()-started
    write_json(folder/f"collection-{it:03d}.json",dict(episodes=episode,valid_student_transitions=rows,
        cumulative_control_intervals=spent,wall_s=wall,approved_workers=workers.width,peak_concurrent_requests=peak,
        rate_valid_per_s=rows/max(wall,1.e-9),sampler="ascending physical episode id; fixed policy"))
    return [records[k] for k in sorted(records)],spent,rows


def ppo_update(model,opt,records,draw):
    tensor=lambda a:torch.tensor(a,device="cuda")
    tables=[]
    used=0
    with torch.no_grad():
        for record in records:
            x,cmd,z,r=[tensor(record[k]) for k in ("features","command","latent","reward")]
            mu,v,_=model.outputs(x,cmd)
            logp=Normal(mu,model.log_std.exp()).log_prob(z).sum(-1)
            advantages=torch.empty_like(v)
            # CPU backwards scan avoids thousands of scalar GPU launches.
            delta=r.cpu().numpy()-v.cpu().numpy()
            delta[:-1]+=.99*v[1:].cpu().numpy()
            acc=0.
            for j in range(len(delta)-1,-1,-1):
                acc=float(delta[j])+.99*.95*acc
                delta[j]=acc
            advantages.copy_(tensor(delta))
            n=min(len(r),ROLLOUT-used)
            tables.append(tuple(a[:n] for a in (x,cmd,z,logp,advantages,v+advantages)))
            used+=n
            if used==ROLLOUT: break
    if used!=ROLLOUT: raise ValueError("PPO requires 8192 real student transitions")
    x,cmd,z,old,adv,ret=[torch.cat(parts) for parts in zip(*tables)]
    adv=(adv-adv.mean())/(adv.std()+1.e-6)
    for _ in range(4):
        for i in torch.randperm(ROLLOUT,device="cuda",generator=draw).chunk(8):
            mu,value,_=model.outputs(x[i],cmd[i])
            dist=Normal(mu,model.log_std.exp())
            ratio=(dist.log_prob(z[i]).sum(-1)-old[i]).exp()
            objective=torch.minimum(ratio*adv[i],ratio.clamp(.8,1.2)*adv[i])
            loss=-objective.mean()+.5*F.mse_loss(value,ret[i])-.0005*dist.entropy().sum(-1).mean()
            if not torch.isfinite(loss): raise FloatingPointError("Nonfinite PPO update")
            opt.zero_grad(set_to_none=True);loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),.5);opt.step()
            with torch.no_grad(): model.log_std.clamp_(-4.,-.8)


def physics_account(folder):
    # Completed native case receipts are the only source of paid integration.
    result=dict(control_intervals=0,physics_steps=0,teacher_prefix_intervals=0,
                student_intervals=0,valid_student_transitions=0,train_episodes=0)
    for path in (folder/"episodes").glob("*/result.json"):
        case=json.loads(path.read_text())
        result["control_intervals"]+=case["active"]+case["prefix"]
        result["physics_steps"]+=case["physics_steps"]
        result["teacher_prefix_intervals"]+=case["prefix"]
        result["student_intervals"]+=case["active"]
        # A terminal partial 20ms interval is charged to physics but excluded from PPO.
        result["valid_student_transitions"]+=case["active"]-int(bool(case["active"] and case["physics_steps"]%10))
        result["train_episodes"]+=1
    return result


def fit(args):
    method,seed,block=args.method,args.seed,args.block
    if seed not in SEEDS or (method!="warm" and not 1<=block<=4): raise ValueError((method,seed,block))
    folder=(args.root/"B"/"warm"/f"seed{seed}" if method=="warm" else
            args.root/"B"/method/f"seed{seed}"/f"block{block}")
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/"result.json").exists(): return
    data,home,identity=training_data(args.root,"cuda",method)
    torch.manual_seed(seed)
    draw=torch.Generator(device="cuda").manual_seed(seed+block*10000)
    net=HomeLow().cuda()
    opt=torch.optim.Adam(net.parameters(),lr=.0003)
    if method!="warm":
        parent=(args.root/"B"/"warm"/f"seed{seed}"/"full.pt" if block==1 else folder.parent/f"block{block-1}"/"full.pt")
    else: parent=None
    full=folder/"full.pt"
    restore=full if full.exists() else parent
    steps=it=spent=ppo=0
    if restore:
        ck=torch.load(restore,map_location="cuda",weights_only=False)
        inherited_warm=(method!="warm" and block==1 and restore==parent)
        if inherited_warm:
            if ck["method"]!="warm" or ck["bc_updates"]!=8000 or len(ck["reference_membership"])!=40:
                raise ValueError("Incomplete or unrecognized common v2.0 BC parent")
        elif ck["reference_membership"]!=identity:
            raise ValueError("Changed BC membership on resume")
        net.load_state_dict(ck["model"]);opt.load_state_dict(ck["optimizer"])
        if restore==full:
            draw.set_state(ck["draw"].cpu())
            steps,it,spent,ppo=ck["bc_updates"],ck.get("iteration",0),ck.get("spent",0),ck.get("ppo_updates",0)
    else:
        net.home.copy_(torch.tensor(home,device="cuda"))
        net.mean.copy_(data["features"].mean(0));net.std.copy_(data["features"].std(0,unbiased=False).clamp_min(.02))
        shift=torch.cat((net.home,net.home.new_zeros(4)))
        net.bound.copy_((data["teacher"]-shift).abs().amax(0).mul(1.3).clamp(.08,1.))
    net.est.requires_grad_(method=="warm")
    total=8000 if method=="warm" else 1024
    from scripts.multimodal.mm04_gpu_slots import heavy
    with heavy(args.root) if steps<total else nullcontext():
        for step in range(steps+1,total+1):
            loss=supervised(net,opt,data,draw,method=="warm")
            if step%100==0 or step in (1,total):
                save_checkpoint(full,net,opt,draw,step,seed,method,block,identity)
                write_json(folder/"progress.json",dict(method=method,seed=seed,block=block,bc_updates=step,
                           loss_control_velocity_support=loss,ppo_updates=0,control_intervals=0))
    if method!="warm":
        with native_workers(args) as workers:
            while it<128:
                workers.boundary(folder,it)
                records,next_spent,n=native_rolls(args,net,folder,it,spent,workers)
                if method=="L-PPO" and n>=ROLLOUT:
                    with heavy(args.root):
                        ppo_update(net,opt,records,draw)
                    ppo+=32
                spent=next_spent;it+=1
                save_checkpoint(full,net,opt,draw,total,seed,method,block,identity,
                                iteration=it,spent=spent,ppo_updates=ppo)
                write_json(folder/"progress.json",dict(method=method,seed=seed,block=block,bc_updates=total,
                           ppo_updates=ppo,control_intervals=spent,iteration=it))
                if n<ROLLOUT: break
                job=os.environ.get("MM04_JOB_NAME")
                if job and (args.root/"F/yield"/job).is_file():
                    raise SystemExit(75)
        for i in range(40):
            native_job(args,net,folder/"evaluation"/f"{i:02d}",i,"dev",seed,False)
    physics=physics_account(folder)
    if physics["control_intervals"]!=spent: raise ValueError("Native receipts differ from settled control budget")
    write_json(folder/"result.json",dict(method=method,seed=seed,block=block,bc_updates=total,
               ppo_updates=ppo,ppo_transitions=(ppo//32)*ROLLOUT,
               actual=dict(BC=total,PPO=ppo,**physics),control_intervals=spent,full=str(full)))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--seed",type=int,required=True)
    parser.add_argument("--method",choices=("warm","L-BC","L-PPO"),required=True)
    parser.add_argument("--block",type=int,default=0)
    parser.add_argument("--native",type=Path,default=ROOT/".venv/bin/python")
    parser.add_argument("--workers",type=int,choices=range(1,17),default=1)
    fit(parser.parse_args())

