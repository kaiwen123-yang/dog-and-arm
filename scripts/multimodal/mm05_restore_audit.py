"""Independent, update-free restoration of final paid packages and their retained raw records."""
from pathlib import Path
import torch
from scripts.multimodal.mm05_common import ROOT,read,digest,write
from scripts.multimodal.mm05_q import Q9
from scripts.multimodal.mm05_policy import load_low


def retention():
    old=read(ROOT/"F/early-retention.json")
    missing=[];gpu_missing=[];native_rows=total_rows=gpu_batches=0
    for mark in (ROOT/"B").glob("L05-*/*/block*/rollout*/consumed.json"):
        for case in mark.parent.glob("episode*/result.json"):
            n=read(case)["active"]
            if not n:continue
            total_rows+=n;data=case.parent/"data.npz"
            if not data.is_file() and not (ROOT/"retained"/data.relative_to(ROOT)).is_file():
                missing.append(str(case));native_rows+=n
    for mark in (ROOT/"F/GPU").glob("*/block*/rollout*/consumed.json"):
        gpu_batches+=1;data=mark.parent/"pending.pt"
        if not data.is_file() and not (ROOT/"retained"/data.relative_to(ROOT)).is_file():
            gpu_missing.append(str(mark.parent))
    original={str(Path(r["rollout"])/v["episode"]/"result.json") for r in old["native"] for v in r["episodes"]}
    newly_missing=sorted(set(missing)-original);new_gpu=sorted(set(gpu_missing)-set(old["GPU"]))
    return dict(nonempty_native_rows=total_rows,early_native_missing_episodes=len(missing),early_native_missing_rows=native_rows,
        GPU_rollouts=gpu_batches,GPU_missing_pending_batches=len(gpu_missing),additional_native_missing=newly_missing,
        additional_GPU_missing=new_gpu,all_later_raw_retained=not(newly_missing or new_gpu))


def restore(frozen):
    rows=[]
    for c in frozen:
        if c["method"]=="old-H9":continue
        meta=read(Path(c["source"]));file=Path(meta["checkpoint"])
        if digest(file)!=meta["sha256"]:raise ValueError(("frozen full package drift",file))
        full=torch.load(file,map_location="cpu",weights_only=False)
        deploy=torch.load(c["checkpoint"],map_location="cpu",weights_only=False)
        chain=Q9(260 if full["identity"]["high_kind"]=="H9" else 96,"cpu")
        chain.load(full["learner"])
        if any(not torch.equal(x,deploy["actor_weights"][k]) for k,x in chain.actor.state_dict().items()):
            raise ValueError(("full/deploy mismatch",c["method"],c["seed"]))
        if full["unconsumed_queue_ids"] or tuple(full["credit"])!=(0,0):raise ValueError(("unfinished final chain",file))
        replay=full["replay_shards"]
        for shard in replay:
            p=Path(shard)
            if not p.is_file() or read(p.parent/"identity.json")["identity"]["actuation_low_sha"]!=full["identity"]["actuation_low_sha"]:
                raise ValueError(("lost or changed execution identity",p))
        rows.append(dict(method=c["method"],seed=c["seed"],full=str(file),sha256=meta["sha256"],
            actual_optimizer_and_networks_loaded=True,actor_matches_deploy=True,replay_shards_verified=len(replay),
            paid=full["paid"],retained=full["retained"],rolled_back=full["rolled_back"],remaining_credit=full["credit"],
            dedicated_noise_rng="noise_draw" in full,sampler_rng="rng" in full["sampler"]))
    lows=[]
    for pattern in ("B/L05-*/*/block2/full.pt","F/GPU/*/block2/full.pt"):
        for file in sorted(ROOT.glob(pattern)):
            cp=torch.load(file,map_location="cpu",weights_only=False);model=load_low(file,"cpu")
            opt=torch.optim.Adam([p for p in model.parameters() if p.requires_grad],lr=3e-5)
            opt.load_state_dict(cp["optimizer"])
            if cp["unconsumed_queue_ids"] or cp["remaining_UTD_credit"] or cp["iteration"]!=128:raise ValueError(file)
            lows.append(dict(path=str(file),seed=cp["seed"],method=cp["method"],actual_full_optimizer_loaded=True,
                paid=cp["paid"],rollout_draw_rng=cp["draw"].numel(),remaining_credit=cp["remaining_UTD_credit"]))
    result=dict(frozen_students=rows,final_low=lows,raw_retention=retention(),additional_optimizer_updates=0,additional_physics_substeps=0)
    write(ROOT/"F/final-restore.json",result);return result
