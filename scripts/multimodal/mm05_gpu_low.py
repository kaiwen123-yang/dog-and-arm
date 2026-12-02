"""One physical GPU pool, three fixed-width calibrations, then matched real PPO."""
import pickle
import sys
import time
from pathlib import Path
import numpy as np
import torch
from torch.distributions import Normal
import mujoco_warp as mw
import warp as wp

from scripts.multimodal.mm03_a_train import save
from scripts.multimodal.mm04_b_native import case
from scripts.multimodal.mm05_common import *
from scripts.multimodal.mm05_low import get_model,reference,supervised,ppo
from scripts.multimodal.mm05_policy import precision
from scripts.multimodal.mm05_gpu_env import Worlds,tv
from scripts.multimodal.correction_teacher import P6CorrectionTeacher
from scripts.multimodal.collect_feasibility import teacher_config
from scripts.multimodal.mm02_physics import scenes
from scripts.b0.eval_contact_segments import continuous_initial


def pack_world(w):
    teachers={k:t.snapshot(pending_boundary=True) for k,t in w.teachers.items() if t._pending}
    return dict(data={k:v.cpu() for k,v in w.t.items()},
        bookkeeping={k:getattr(w,k).cpu() for k in ("hist","past","prev","arm","unload","age","tick","which","startyaw","stop","stopping")},
        teachers=teachers)


def restore_world(w,p):
    for k,v in p["data"].items():w.t[k].copy_(v)
    mw.forward(w.g,w.d)
    for k,v in p["data"].items():w.t[k].copy_(v)
    for k,v in p["bookkeeping"].items():getattr(w,k).copy_(v)
    w.teachers={};w.armids=set()
    for k,ts in p["teachers"].items():
        idx=int(w.which[k]);cfg=teacher_config(w.side,case(idx,"train")["goal"],scenes()[w.scene])
        initial,_,_=continuous_initial(w.m,cfg,None)
        t=P6CorrectionTeacher(w.m,initial,cfg);t.restore(ts);w.teachers[k]=t;w.armids.add(k)


class Pool:
    def __init__(self,n,rng):
        self.n=n;self.rng=rng
        keys=[(case(i%40,"train")["scene"],case(i%40,"train")["side"]) for i in range(n)]
        self.worlds=[Worlds([i for i,k in enumerate(keys) if k==key],*key,rng) for key in sorted(set(keys))]
    def pack(self):return dict(worlds=[pack_world(w) for w in self.worlds],rng=self.rng.bit_generator.state,n=self.n)
    def restore(self,p):
        if p["n"]!=self.n:raise ValueError("Changed GPU physics batch shape")
        for w,ws in zip(self.worlds,p["worlds"],strict=True):restore_world(w,ws)
        self.rng.bit_generator.state=p["rng"]


@torch.no_grad()
def fixed(m,x,c):
    # Every behavior head call, including value bootstraps, uses padded16. Physical batch sizes are independent.
    out=[m.parts(x[i:i+16],c[i:i+16]) for i in range(0,len(x),16)]
    return tuple(torch.cat(z) for z in zip(*out))


def rollout(pool,m,rng,dest):
    start=time.monotonic();n=pool.n;steps=8192//n
    records={k:[] for k in ("features","command","latent","old_logp","value","reward","next_value","substeps","terminated","truncated")}
    begin=0;elapsed=0.
    journal=dest/"ongoing.pt" if dest else None
    if journal and journal.exists():
        saved=torch.load(journal,map_location="cpu",weights_only=False)
        pool.restore(saved["environment"]);rng.set_state(saved["draw"])
        begin=saved["next_tick"];records=saved["records"];elapsed=saved["elapsed_s"]
    for tick in range(begin,steps):
        with torch.no_grad():
            obs=[w.features() for w in pool.worlds]
            x,c=[torch.cat(v) for v in zip(*obs)]
            base,mu,val=fixed(m,x,c)
            z=mu+torch.randn(mu.shape,device="cuda",generator=rng)*m.log_std.exp()
            logp=Normal(mu,m.log_std.exp()).log_prob(z).sum(1)
            low=(base+m.bound*z.tanh()).clamp(-1,1)
            offset=0;results=[]
            for w in pool.worlds:
                sl=slice(offset,offset+w.n);results.append(w.step(low[sl],c[sl]));offset+=w.n
            nx,nc=[torch.cat(v) for v in zip(*(w.features() for w in pool.worlds))]
            _,_,nv=fixed(m,nx,nc)
            r,count,terminal,trunc=[torch.cat(v) for v in zip(*results)]
            for w,(_,_,term,cut) in zip(pool.worlds,results):w.reset(torch.where(term|cut)[0].tolist())
            # Real rollout boundaries bootstrap the actual successor. The physical episode and its history survive.
            if tick==steps-1:trunc=~terminal
            for k,v in zip(records,(x,c,z,logp,val,r,nv,count,terminal,trunc),strict=True):records[k].append(v.detach().cpu().numpy())
        if dest and (tick%8==0 or tick+1==steps):
            save(journal,dict(next_tick=tick+1,environment=pool.pack(),draw=rng.get_state(),records=records,
                    elapsed_s=elapsed+time.monotonic()-start))
            write(dest/"collecting.json",dict(valid=(tick+1)*n,solver_substeps=(tick+1)*n*10,worlds=n))
    rec={k:np.stack(v) for k,v in records.items()}
    if dest:
        np.savez_compressed(dest/"native-boundaries.npz",**{k:rec[k] for k in ("substeps","terminated","truncated","reward")})
    if not np.all((rec["substeps"]>=1)&(rec["substeps"]<=10)) or (rec["terminated"] & rec["truncated"]).any():
        raise ValueError(f"Invalid physical boundaries in {dest}: {np.unique(rec['substeps'],return_counts=True)}")
    adv=np.zeros_like(rec["reward"])
    for k in range(n):
        adv[:,k]=gae(rec["reward"][:,k],rec["value"][:,k],rec["next_value"][:,k],rec["substeps"][:,k],
                    rec["terminated"][:,k],rec["truncated"][:,k])
    rec.update(adv=adv,ret=adv+rec["value"])
    metrics=dict(students=8192,student_substeps=int(rec["substeps"].sum()),all_solver_substeps=81920,
         masked_post_terminal_substeps=int(81920-rec["substeps"].sum()),terminated=int(rec["terminated"].sum()),
         truncated=int(rec["truncated"].sum()),short_terminal=int(((rec["substeps"]<10)&rec["terminated"]).sum()),
         wall_s=elapsed+time.monotonic()-start)
    return {k:v.reshape((-1,*v.shape[2:])) for k,v in rec.items()},metrics


def main():
    precision();wp.init()
    stream=wp.Stream("cuda:0");wp.set_stream(stream);torch.cuda.set_stream(wp.stream_to_torch(stream))
    ident=read(ROOT/"A/A0-initial-parent.json")["selected"];data,members=reference();root=ROOT/"F/GPU"
    root.mkdir(parents=True,exist_ok=True)
    rates={};torch.manual_seed(1701);ref=get_model(Path(ident["1701"]["low"]),data)
    for n in (64,256,512):
        p=root/f"shape{n}";receipt=p/"calibration.json"
        if not receipt.exists():
            p.mkdir(exist_ok=True)
            if (p/"collecting.json").exists() and not (p/"ongoing.pt").exists():
                # Charge an interrupted shape against its own fixed allowance. Never replay a paid prefix to tune a shape.
                old=read(p/"collecting.json")
                write(receipt,dict(admitted=False,valid=old["valid"],all_solver_substeps=old["solver_substeps"],reason="interrupted partial calibration"))
            else:
                try:
                    pool=Pool(n,np.random.default_rng(1701));g=torch.Generator(device="cuda").manual_seed(1701)
                    _,v=rollout(pool,ref,g,p)
                    write(receipt,dict(admitted=True,valid=8192,rate=8192/v["wall_s"],**v));del pool
                except (OverflowError,torch.OutOfMemoryError) as err:
                    spent=read(p/"collecting.json") if (p/"collecting.json").exists() else dict(valid=0,solver_substeps=0)
                    write(receipt,dict(admitted=False,reason=str(err),**spent))
                if receipt.exists() and (p/"ongoing.pt").exists():(p/"ongoing.pt").unlink()
                torch.cuda.empty_cache()
        j=read(receipt)
        if j["admitted"]:rates[n]=j["rate"]
    if not rates:
        write(ROOT/"F/GPU-result.json",dict(status="NA",reason="All three registered physical batch shapes failed capacity or their bounded calibration",calibration=[read(root/f"shape{n}/calibration.json") for n in (64,256,512)]));return
    width=max(rates,key=rates.get)
    write(root/"shape.json",dict(selected=width,decision_rates=rates,protocol=PROTOCOL))
    pool=Pool(width,np.random.default_rng(1701));base_env=pool.pack()
    for block in (1,2):
        for seed in SEEDS:
            p=root/f"{seed}/block{block}";p.mkdir(parents=True,exist_ok=True)
            full=p/"full.pt";parent=Path(ident[str(seed)]["low"])
            torch.manual_seed(seed);m=get_model(parent,data)
            opt=torch.optim.Adam([t for t in m.parameters() if t.requires_grad],lr=3e-5)
            draw=torch.Generator(device="cuda").manual_seed(seed)
            prior=full if full.exists() else (root/f"{seed}/block1/full.pt" if block==2 else None)
            start=0;paid=dict(students=0,student_substeps=0,all_solver_substeps=0,masked_post_terminal_substeps=0,terminated=0,truncated=0,short_terminal=0,ppo=0,bc=0)
            if prior:
                cp=torch.load(prior,map_location="cpu",weights_only=False)
                if cp["parent_sha"]!=digest(parent):raise ValueError("GPU parent changed")
                m.load_state_dict(cp["model"]);opt.load_state_dict(cp["optimizer"]);draw.set_state(cp["draw"])
                pool.restore(cp["environment"])
                if prior==full:start=cp["iteration"];paid=cp["paid"]
            else:
                pool.restore(base_env)
                pool.rng.bit_generator.state=np.random.default_rng(seed).bit_generator.state
            for it in range(start,128):
                dst=p/f"rollout{it:03d}";dst.mkdir(exist_ok=True);raw=dst/"pending.pt"
                if raw.exists():
                    pending=torch.load(raw,map_location="cpu",weights_only=False);d,v=pending["data"],pending["actual"]
                    pool.restore(pending["env"]);draw.set_state(pending["draw"])
                else:
                    d,v=rollout(pool,m,draw,dst);save(raw,dict(data=d,actual=v,env=pool.pack(),draw=draw.get_state(),version=it))
                ppo(m,opt,d,draw);supervised(m,opt,data,draw,8)
                for k in paid:
                    if k in v:paid[k]+=v[k]
                paid["ppo"]+=32;paid["bc"]+=8
                save(full,dict(schema="MM05-L16",parent=str(parent),parent_sha=digest(parent),model=m.state_dict(),optimizer=opt.state_dict(),
                    draw=draw.get_state(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(),environment=pool.pack(),
                    paid=paid,retained=paid,rolled_back=0,iteration=it+1,unconsumed_queue_ids=[],remaining_UTD_credit=0,
                    seed=seed,method="L05-PPO-GPU",block=block,members=members,behavior_protocol=PROTOCOL))
                write(dst/"consumed.json",dict(version=it,actual=v,ppo=32,bc=8))
                if (dst/"ongoing.pt").exists():(dst/"ongoing.pt").unlink()
                write(p/"progress.json",dict(iteration=it+1,paid=paid,worlds=width))
            write(p/"result.json",dict(checkpoint=str(full),sha256=digest(full),paid=paid,worlds=width))


if __name__=="__main__":main()
