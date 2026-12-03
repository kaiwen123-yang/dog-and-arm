"""Bounded, resumable real supervised updates for the OBS high-level BC and aggregated DAgger policies."""
import argparse
from collections import Counter
from pathlib import Path
import numpy as np
import torch
from scripts.multimodal.mm03_a_train import save
from scripts.multimodal.mm05_common import read,write,digest,signature
from scripts.multimodal.mm05_policy import precision
from scripts.multimodal.obs_budget import result_root,guard
from scripts.multimodal.obs_actor import sensor,encoder,ABI,Policy,export_info,METHOD_NAMES,schema
from scripts.multimodal.obs_training_data import Data,Segments

def reference_members(root,method,seed,r,update):
    if r or (method=="O-ANA" and seed==1701):return None
    pilot=root/"C/O-ANA/1701/r0";path=pilot/f"members/{update:04d}.json"
    locked=read(path)
    if signature(locked["episodes"])!=locked["sha256"]:raise ValueError("Pilot episode membership changed")
    return locked

def publish_pilot_members(root):
    pilot=root/"C/O-ANA/1701/r0"
    if not (pilot/"train.json").exists():raise ValueError("Await registered 1701 pilot")
    rows=[]
    for i in range(0,4096,256):
        path=pilot/f"members/{i:04d}.json";r=read(path)
        if signature(r["episodes"])!=r["sha256"]:raise ValueError("Reference membership digest mismatch")
        rows.append(dict(start_update=i,until_update=i+255,episode_count=len(r["episodes"]),episodes=r["episodes"],
            membership_sha256=r["sha256"],receipt_sha256=digest(path)))
    result=dict(epochs=rows,reference_deploy=read(pilot/"train.json")["sha256"],
         scope="All later O-ANA and V-ANA round-zero seeds use these exact registered training episodes at each update. Seed RNG remains independent.")
    dest=root/"C/matched-initial-sequence.json"
    if dest.exists() and read(dest)!=result:raise ValueError("Published initial source identity changed")
    if not dest.exists():write(dest,result)
    return result

def run(root,method,seed,r):
    root=result_root(root);d=root/f"C/{method}/{seed}/r{r}";d.mkdir(exist_ok=True,parents=True)
    with guard(d/"train.lock"):
        definition=root/"C/actor-schema.json"
        if not definition.exists():write(definition,schema())
        elif read(definition)!=schema():raise ValueError("Registered OBS actor semantics changed")
        if (d/"train.json").is_file():return
        precision();torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
        spec=sensor(method,root,seed,r);v=encoder(spec,"cuda")
        path=d/"resume.pt";prior=d.parent/f"r{r-1}/resume.pt"
        p=torch.load(path,map_location="cpu",weights_only=False) if path.exists() else None
        parent=torch.load(prior,map_location="cpu",weights_only=False) if not p and r else None
        reference=reference_members(root,method,seed,r,0)
        if reference:publish_pilot_members(root)
        init_ids=set(p["active"]) if p else ({x["id"] for x in reference["episodes"]} if reference else None)
        data=Data(root,method,seed,r,spec,v,"cuda",init_ids)
        if r:
            from scripts.multimodal.obs_dagger_diagnostics import summarize
            summarize(d/"dagger")
        if r==0 and len({(m["side"],m["goal"]) for m,a in data.entries.values()})<4:raise ValueError("Await four training tasks")
        nfile=root/f"C/normalization/{method}.pt";nfile.parent.mkdir(exist_ok=True,parents=True)
        with guard(nfile.with_suffix(".lock")):
            if not nfile.exists():
                save(nfile,data.norm()|dict(members=data.membership(),method=method,spec=spec))
        norm=torch.load(nfile,map_location="cpu",weights_only=False)
        if norm["spec"]!=spec:raise ValueError("Actor input sensor identity changed")
        scale=np.array([.07,.08]+[1.]*7,"f")
        model=Policy(spec,norm["mean"],norm["std"],scale).cuda()
        opt=torch.optim.AdamW(model.parameters(),lr=.0003 if r==0 else .0001,weight_decay=1e-5,fused=True)
        prev=p or parent
        if prev:
            if (prev["abi"],prev["method"],prev["seed"],prev["spec"],prev["normalization"])!=(ABI,method,seed,spec,digest(nfile)):
                raise ValueError("Attempted cross-ABI learning resume")
            model.load_state_dict(prev["model"]);opt.load_state_dict(prev["optimizer"])
            for q in opt.param_groups:q["lr"]=.0003 if r==0 else .0001
            torch.set_rng_state(prev["torch_rng"]);torch.cuda.set_rng_state_all(prev["cuda_rng"])
        sampler=Segments(data,seed+10017*r,p["sampler"] if p else None)
        aux=tuple(torch.tensor(norm[k],device="cuda") for k in ("aux_mean","aux_std"))
        updates=p["updates"] if p else 0;target=4096 if r==0 else 2048
        intent=d/"updating.json"
        if intent.exists() and read(intent)["update"]>updates:raise RuntimeError("Uncommitted supervised update; inspect its paid boundary before retry")
        stats={} if not p else p["stats"];cum=0 if not p else p["valid_decisions"]
        def record():
            return dict(abi=ABI,method=method,seed=seed,round=r,spec=spec,mean=norm["mean"],std=norm["std"],label_scale=scale,
                 normalization=digest(nfile),model=model.state_dict(),optimizer=opt.state_dict(),sampler=sampler.pack(),
                 updates=updates,valid_decisions=cum,stats=stats,active=list(data.entries),dataset_sha=member_sha,
                 torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),pending_queries=[],RL_Q_IQL_WM_updates=0)
        members=data.membership();member_sha=signature(members)
        if p and member_sha!=p["dataset_sha"]:raise ValueError("Frozen data membership changed before continuation")
        while updates<target:
            if updates%256==0:
                reference=reference_members(root,method,seed,r,updates)
                data.refresh({x["id"] for x in reference["episodes"]} if reference else None)
                members=data.membership();member_sha=signature(members)
                if reference and member_sha!=reference["sha256"]:raise ValueError("Paired initial training membership mismatch")
                write(d/f"members/{updates:04d}.json",dict(episodes=members,sha256=member_sha,
                    cells=[dict(cell=list(k),episodes=len(v),valid_rows=sum(len(i) for _,i in v)) for k,v in sorted(data.cells.items())]))
            opt.zero_grad(set_to_none=True);loss,stats=sampler.loss(model,aux);loss.backward()
            norm_grad=torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
            if not torch.isfinite(norm_grad):raise ValueError("Nonfinite supervised gradient")
            write(intent,dict(update=updates+1,previous_committed=updates,scope="one optimizer step"))
            opt.step();updates+=1;cum+=stats["valid"]
            save(path,record())
            if updates==1 or updates%64==0:
                write(d/"progress.json",dict(method=method,seed=seed,round=r,optimizer_updates=updates,
                    valid_sampled_decisions=cum,training_episodes=len(members),**stats))
        policy=d/"deploy.pt";save(policy,export_info(record()))
        write(d/"train.json",dict(method=method,display=METHOD_NAMES[method],seed=seed,round=r,updates=updates,valid_sampled_decisions=cum,
            deploy=str(policy),sha256=digest(policy),full=str(path),dataset_sha=member_sha,
            train_source_counts=dict(Counter(x["source"] for x in members)),sensor=spec,normalization=str(nfile),
            head_initialization="new seed-specific GRU and high9 head; prior round continued with optimizer",
            sampling_recipe="stratified teacher + student source alternation, then task/stage/pose/command error" if r else "stratified teacher task/stage/pose",
            action_loss_recipe="equal total group weights for normalized vx/wz, arm6 and jaw" if r else "equal normalized 9-channel weights",
            
            allowed_input=["language","proprio52","previous_actual23","executor_previous_command_and_integrators4","exposure_age","real_dt",
              "privileged_geometry_and_progress25" if method=="O-ANA" else "network_encoded_wrist_RGBD"],
            phase_supervision="auxiliary target",forbidden_action_answer_inputs=False,RL_Q_IQL_WM_updates=0))
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--root",required=True,type=Path)
    ap.add_argument("--seed",required=True,type=int,choices=(1701,1702,1703))
    ap.add_argument("--method",required=True,choices=("O-ANA","V-ANA"));ap.add_argument("--round",required=True,type=int,choices=range(5))
    args=ap.parse_args();run(args.root,args.method,args.seed,args.round)

