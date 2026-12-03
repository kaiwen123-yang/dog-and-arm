"""MM06 production entry for a single registered learner quantum, offline reward calibration or IQL."""
import argparse
import fcntl
import os
import random
import time
from pathlib import Path
import numpy as np
import torch

from scripts.multimodal.mm03_a_train import save
from scripts.multimodal.mm05_common import read,write,digest,signature,REPO
from scripts.multimodal.mm06_learner import Replay,Learner,FIELDS
from scripts.multimodal.mm06_native import Pool
from scripts.multimodal.mm06_reward import ROOT,calibration
from scripts.multimodal.mm06_rollout import Sampler,act

BLOCK=524288
MEASURES=("students","substeps","frame0","true_terminals","short_terminals","truncated")
ABI="MM06-high-native-Q-v1"
PRIV_DIM=113

def deploy(policy,common,common_sha,actor,method,identity):
    save(policy,dict(schema=ABI,common=str(common),common_sha=common_sha,actor_weights=actor.state_dict(),
                     method=method,identity=identity))

def package(path):
    from scripts.multimodal.mm06_policy import Group06
    p=torch.load(path,map_location="cpu",weights_only=False)
    if p.get("schema")!=ABI:
        group=Group06(p);return group,group.actor,p
    if digest(p["common"])!=p["common_sha"]:raise ValueError("Frozen representation changed")
    group=Group06(p["common"]);group.actor.load_state_dict(p["actor_weights"])
    return group,group.actor,p

def folder_for(method,seed,block):return ROOT/f"D/main/{method}/{seed}/block{block}"

def implementation_identity():
    actual={name:digest(REPO/("scripts/multimodal/mm06_"+name+".py")) for name in
            ("policy","common_bc","native","reward","rollout","learner","main")}
    migration=ROOT/"F/budget-gate-abi.json"
    if migration.exists():
        receipt=read(migration)
        # An exact paired source hash records the reserve-only change to this driver.
        # Representation, physics interface, optimizer, reward and data identities still match individually.
        if actual["main"] in receipt.get("compatible_driver_hashes",[receipt["budget_guard_source_sha"]]):
            actual["main"]=receipt["compatible_previous_source_sha"]
    return actual

def same_identity(record,expected):
    if record==expected:return True
    proof=ROOT/"F/budget-gate-abi.json"
    if not proof.exists():return False
    migration=read(proof);stored=dict(record["implementation"])
    if stored["main"] not in migration["compatible_driver_hashes"]:return False
    stored["main"]=migration["compatible_previous_source_sha"]
    return (record|dict(implementation=stored))==expected

def active_hold(seed,method,block):
    reserve=ROOT/f"F/paid-reservations/{seed}-CUR.json"
    if method!="M06-CUR" or block!=1 or not reserve.is_file():return None
    r=read(reserve)
    approved=ROOT/f"F/authorizations/{seed}-CUR-replacement.json"
    if approved.exists():
        consent=read(approved)
        if (consent.get("approved") is True and consent.get("decisions")==r["reserved_decisions"]
                and consent.get("source")):return None
    return r

def identity(common,group):
    return dict(common=str(common),common_sha=digest(common),low=group.id["low"],low_sha=group.id["actuation_low_sha"],
                action_map=signature(group.limits),reward_sha=digest(ROOT/"C/reward-v2.json"),
                latent_version=signature([digest(common),group.dim,group.id["normalization_sha"]]),
                implementation=implementation_identity(),
                inference="padded16-FP32",schema=ABI)

def quantum(args):
    folder=folder_for(args.method,args.seed,args.block);folder.mkdir(parents=True,exist_ok=True)
    with (folder/"writer.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        return transfer(args,folder)

def transfer(args,folder):
    from scripts.multimodal.mm06_common_bc import BCPool
    from scripts.multimodal.mm06_policy import Group06
    method,seed,block=args.method,args.seed,args.block
    if args.worlds not in (5,6) or not 1<=block<=4:raise ValueError("Unregistered width or block")
    if args.target is not None and (not 0<args.target<=BLOCK or args.target%8192):raise ValueError("Invalid cumulative quantum")
    if (folder/"complete.json").is_file():return
    common=ROOT/f"H06-common/{seed}/best.pt"
    lock=common.with_suffix(".json")
    if not lock.is_file():raise ValueError("Common selection has not closed")
    torch.manual_seed(seed);random.seed(seed);np.random.seed(seed)
    group=Group06(common);ident=identity(common,group)
    selected=read(lock)
    if selected["sha256"]!=ident["common_sha"] or selected["updates"]!=8192:raise ValueError("Common parent selection or paid budget mismatch")
    if read(ROOT/"C/reward-v2.json")["implementation_sha256"]!=digest(REPO/"scripts/multimodal/mm06_reward.py"):raise ValueError("Changed reward recipe")
    learner=Learner(group.actor,group.dim,PRIV_DIM,seed)
    draw=np.random.default_rng(seed+191)
    bc=BCPool(seed,block,device="cuda")
    full=folder/"full.pt";paid={k:0 for k in MEASURES};chunk=0;saved=None;segments=[]
    baseline=learner.counts.copy();width=args.worlds
    source=None
    if full.exists():source=full
    elif block>1:
        previous_method="M06-CUR" if method=="M06-CUR-WM" and block==3 else method
        prev=folder_for(previous_method,seed,block-1)
        if not (prev/"complete.json").is_file():raise ValueError("Parent block incomplete")
        source=prev/"full.pt"
    if source:
        p=torch.load(source,map_location="cpu",weights_only=False)
        if p["schema"]!=ABI or not same_identity(p["identity"],ident):raise ValueError("Cross-ABI resume or parent")
        if source==full and (p["method"]!=method or p["block"]!=block or p["seed"]!=seed):raise ValueError("Wrong chain identity")
        learner.load(p["learner"]);draw.bit_generator.state=p["draw"];segments=p["replay"]
        torch.cuda.set_rng_state(p["cuda_rng"]);torch.set_rng_state(p["torch_rng"])
        np.random.set_state(p["np_rng"]);random.setstate(p["python_rng"])
        saved=p["sampler"]
        if source==full:
            baseline=p["baseline"];paid=p["paid"];chunk=p["chunk"]
            if p.get("BC_members_sha")!=bc.signature:raise ValueError("Common BC membership changed across resume")
        else:baseline=learner.counts.copy()
    if method=="M06-CUR-WM" and block<=2:raise ValueError("WM starts only at CUR2")
    replay=Replay(segments);requested=args.target or min(BLOCK,chunk*256+8192)
    reservation=active_hold(seed,method,block)
    target=min(requested,BLOCK-reservation["reserved_decisions"]) if reservation else requested
    held=target<requested
    def mark_hold():
        write(folder/"paid-hold.json",dict(seed=seed,method=method,block=block,retained=chunk*256,
            requested=requested,reserved=reservation["reserved_decisions"],source=reservation["original_fault"],
            recovery="Same full.pt and exact native lanes; final 256 require explicit user authorization."))
    def progress():
        return dict(method=method,seed=seed,block=block,chunk=chunk,lane_width=width,paid=paid,retained=paid,
            updates=learner.counts,block_updates={k:learner.counts[k]-baseline[k] for k in baseline},
            replay_cursor=replay.total,remaining_credit=[0,0],unknown_pending="see per-transaction guards",
            gradient_sample=learner.last)
    def check_end():
        if chunk*256!=BLOCK:return
        counts=progress()["block_updates"]
        if paid["students"]!=BLOCK or counts["BC"]!=2048:raise ValueError("Block budget mismatch")
        if ("CUR" in method and paid["frame0"]*2<BLOCK) or ("CUR" not in method and paid["frame0"]!=BLOCK):raise ValueError("Frame-zero quota mismatch")
        Q=method!="M06-BC"
        if counts["Q"]!=(15360 if block==1 else 16384)*Q or counts["warm_Q"]!=int(block==1 and Q)*2048 or counts["joint_actor"]!=(1920 if block==1 else 2048)*Q:
            raise ValueError("Optimizer budget mismatch")
        out=folder/"deploy.pt";deploy(out,common,ident["common_sha"],learner.actor,method,ident)
        write(folder/"complete.json",progress()|dict(deploy=str(out),deploy_sha=digest(out),full=str(full),full_sha=digest(full)))
    if chunk*256>=target:
        write(folder/"progress.json",progress());check_end()
        if held:mark_hold()
        else:write(folder/f"quantum-{target//8192:02d}.json",progress()|dict(recovery_readback=True,target=target))
        return
    if target-chunk*256>8192:raise ValueError("Skip beyond registered quantum")
    start=time.perf_counter();timer={k:0. for k in ("optimizer_compute_s","replay_decode_s","checkpoint_write_s","bc_decode_s","replay_write_s")}
    def fault(stage,unknown,dest):
        write(folder/"fault.json",dict(stage=stage,at=str(dest),paid_retained=paid,ambiguous_work=unknown,
            automatic_replay=False,reason="Uncommitted paid work has no complete state; no duplicate or cap reset."))
        raise RuntimeError(f"Incomplete {stage} transaction at {dest}")
    with Pool(width) as pool:
        sampler=Sampler(group,pool,seed,method,block,folder,saved)
        while chunk*256<target:
            dest=folder/f"rollouts/{chunk:05d}";dest.mkdir(exist_ok=True,parents=True)
            behavior=dest/"behavior.pt"
            if not behavior.is_file():deploy(behavior,common,ident["common_sha"],learner.actor,method,ident)
            else:
                old=torch.load(behavior,map_location="cpu",weights_only=False)
                if not same_identity(old["identity"],ident) or any(not torch.equal(v.cpu(),old["actor_weights"][k]) for k,v in learner.actor.state_dict().items()):
                    raise ValueError("Behavior snapshot mismatch")
            receipt=dest/"collected.pt"
            if receipt.is_file():
                batch=torch.load(receipt,map_location="cpu",weights_only=False)
                if not same_identity(batch["identity"],ident) or batch["behavior_sha"]!=digest(behavior):raise ValueError("Pending shard identity mismatch")
                sampler.restore(batch["sampler"]);actual=batch["actual"]
            else:
                if (dest/"collecting.json").exists():fault("collection",dict(student_decisions=[0,256],substeps=[0,2560]),dest)
                write(dest/"collecting.json",dict(chunk=chunk,expected_max_students=256,before=paid))
                actual=sampler.collect(dest,behavior,learner.actor,end_block=(chunk+1)*256==BLOCK)
                batch=dict(identity=ident,behavior_sha=digest(behavior),sampler=sampler.pack(),actual=actual,queue=[chunk])
                save(receipt,batch)
            if actual["students"]!=256:raise ValueError("Partial student collection")
            ts=time.perf_counter()
            with np.load(dest/"rows.npz") as f:
                cols={k:f[k] for k in FIELDS}
            timer["replay_decode_s"]+=time.perf_counter()-ts;ts=time.perf_counter()
            if cols["priv"].shape!=(256,PRIV_DIM):raise ValueError("Native privileged critic ABI changed")
            replay.put(folder/"replay",chunk*256,cols);timer["replay_write_s"]+=time.perf_counter()-ts
            prefill=block==1 and (chunk+1)*256<=32768
            warm=method!="M06-BC" and block==1 and (chunk+1)*256==32768
            joint=method!="M06-BC" and not prefill
            guard=dest/"optimizing.json"
            if guard.exists():fault("optimizer",dict(BC=[0,1],normal_Q=[0,8*int(joint)],warm_Q=[0,2048*int(warm)],joint_actor=[0,int(joint)]),dest)
            ts=time.perf_counter();labels=bc.batch(chunk);timer["bc_decode_s"]+=time.perf_counter()-ts
            write(guard,dict(chunk=chunk,warm=warm,joint=joint))
            ts=time.perf_counter()
            def sample():
                tt=time.perf_counter();result=replay.batch(draw);timer["replay_decode_s"]+=time.perf_counter()-tt
                return result
            if joint:
                for _ in range(8):learner.critic(sample())
            term=None
            if method=="M06-CUR-WM":
                from scripts.multimodal.mm06_world import actor_term
                term=lambda actor,b:actor_term(seed,actor,b)
            learner.joint(sample() if joint else None,labels,term)
            if warm:
                for _ in range(2048):learner.critic(sample(),warm=True)
            torch.cuda.synchronize();timer["optimizer_compute_s"]+=time.perf_counter()-ts
            for k in MEASURES:paid[k]+=actual[k]
            chunk+=1;ts=time.perf_counter()
            save(full,dict(schema=ABI,seed=seed,block=block,method=method,identity=ident,learner=learner.pack(),paid=paid,chunk=chunk,
                baseline=baseline,draw=draw.bit_generator.state,replay=replay.pack(),replay_cursor=replay.total,
                sampler=batch["sampler"],unconsumed_queue=[],credit=dict(normal_Q=0,actor=0),torch_rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state(),np_rng=np.random.get_state(),python_rng=random.getstate(),BC_cursor=chunk,BC_members_sha=bc.signature))
            timer["checkpoint_write_s"]+=time.perf_counter()-ts
            write(dest/"consumed.json",dict(chunk=chunk-1,physics=actual,updates=learner.counts,identity=ident,behavior_sha=batch["behavior_sha"]))
            write(folder/"progress.json",progress())
            if warm:
                from scripts.multimodal.mm06_learner import check_calibration
                check_calibration(learner,folder,chunk)
        snapshot=progress()|dict(seconds=time.perf_counter()-start,timing=timer|sampler.timing|pool.timing|replay.timing,
            H2D_D2H_separate_s=None,transfer_note="Host copies included in policy inference and replay decode; no GPU profiler enabled",
            optimizer_lock_s=0.,optimizer_lock="independent per-chain optimizer",barrier_s=None)
        if held:
            write(folder/"quanta/064-held.json",snapshot);mark_hold()
        else:
            write(folder/f"quanta/{chunk//32:03d}.json",snapshot)
            write(folder/f"quantum-{chunk//32:02d}.json",snapshot)
    check_end()

def main():
    ap=argparse.ArgumentParser();sub=ap.add_subparsers(dest="op",required=True)
    sub.add_parser("reward");i=sub.add_parser("iql");i.add_argument("--seed",type=int,choices=(1701,1702,1703),required=True)
    q=sub.add_parser("quantum");q.add_argument("--seed",type=int,choices=(1701,1702,1703),required=True)
    q.add_argument("--method",choices=("M06-BC","M06-RL","M06-CUR","M06-CUR-WM"),required=True)
    q.add_argument("--block",type=int,required=True);q.add_argument("--worlds",type=int,choices=(5,6),required=True)
    q.add_argument("--target",type=int)
    a=ap.parse_args()
    if a.op=="reward":calibration()
    elif a.op=="iql":
        from scripts.multimodal.mm06_iql import run
        run(a.seed)
    else:quantum(a)

if __name__=="__main__":main()
