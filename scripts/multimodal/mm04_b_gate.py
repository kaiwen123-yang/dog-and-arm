"""Historical-best comparison, independent reload checks and single-use continuation receipts."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from scripts.multimodal.mm03_a_train import write_json
from scripts.multimodal.mm04_b import HomeLow, SEEDS, native_job


def load(path):
    return json.loads(path.read_text())


def motion_measurement(folder,row):
    if row["group"] not in ("approach_stop","turn_recenter"):
        return {"required":False,"passed":True}
    with np.load(folder/"transitions.npz") as a:
        if "velocity" not in a or len(a["velocity"])<1100:
            return {"required":True,"passed":False,"reason":"terminated_before_movement_and_stop"}
        velocity=a["velocity"]
        command=a["command"]
        dt=a["substeps"]*.002
        if row["group"]=="approach_stop":
            distance=float((velocity[:600,0]*dt[:600]).sum())
            target=float((command[:600,0]*dt[:600]).sum())
            tolerance=max(.01,.2*abs(target))
            return dict(required=True,achieved_forward_m=distance,target_forward_m=target,
                        tolerance_m=tolerance,passed=bool(abs(target)>.01 and abs(distance-target)<=tolerance))
        sign=(-1 if row["variant"]%2 else 1)
        target=sign*(5.,10.,16.,24.)[row["variant"]//2]
        yaw=float(np.rad2deg((velocity[:600,1]*dt[:600]).sum()))
        recentered=float(np.rad2deg((velocity[:1100,1]*dt[:1100]).sum()))
        tolerance=max(1.,.2*abs(target))
        return dict(required=True,target_yaw_deg=target,achieved_yaw_deg=yaw,
                    recentered_yaw_deg=recentered,tolerance_deg=tolerance,
                    passed=bool(abs(yaw-target)<=tolerance and abs(recentered)<=2.))


def stats(folder):
    rows=[load(folder/f"{i:02d}"/"result.json") for i in range(40)]
    raw=[i for i,r in enumerate(rows) if r["passed"]]
    motion=[motion_measurement(folder/f"{i:02d}",r) for i,r in enumerate(rows)]
    for r,check in zip(rows,motion):
        r["passed"]=r["passed"] and check["passed"]
    by_group={g:sum(r["passed"] for r in rows if r["group"]==g) for g in sorted({r["group"] for r in rows})}
    ids=[i for i,r in enumerate(rows) if r["passed"]]
    tracking=sum(r["mean_tracking_mse"] is None or r["mean_tracking_mse"]>=.25 or not c["passed"]
                 for r,c in zip(rows,motion))
    support=sum(r["failure"]=="wheel_support" for r in rows)
    # Quantiles across the same nonempty stopping conditions only; never let a
    # method improve drift by failing before it actually starts holding.
    reached=[i for i,r in enumerate(rows) if r["active"]>=1500]
    drift=float(np.quantile([rows[i]["stop_drift_m"] for i in reached],.95)) if reached else None
    return dict(by_group=by_group,passed=len(ids),ids=ids,raw_ids=raw,motion=motion,
                motion_rule="v2 endpoint measurement, +/-20% or 1cm/1deg; return yaw within 2deg",
                tracking=tracking,support=support,
                completed=reached,drift=drift,folder=str(folder))


def qualifies(old,new):
    keep=all(new["by_group"][k]>=v for k,v in old["by_group"].items())
    gained=new["passed"]>=old["passed"]+4 and keep
    drift=(new["completed"]==old["completed"] and old["drift"] is not None and old["drift"]>0 and
           new["drift"]<=.8*old["drift"] and new["passed"]>=old["passed"] and keep and
           new["tracking"]<=old["tracking"] and new["support"]<=old["support"])
    return bool(gained or drift)


def ranked(root,method,seed,block):
    folder=root/"B"/method/f"seed{seed}"
    old=stats(root/"B"/"legacy"/f"seed{seed}")
    confirmed=root/"B"/"review"/method
    for prev in range(1,block):
        record=confirmed/f"block{prev}"/"decision.json"
        if record.is_file():
            best=load(record).get("confirmed",{}).get(str(seed))
            if best is not None and qualifies(old,best):
                old=best
    current=stats(folder/f"block{block}"/"evaluation")
    return old,current


def inspect(args):
    out=args.root/"B"/"review"/args.method/f"block{args.block}"
    out.mkdir(parents=True,exist_ok=True)
    if (out/"screen.json").exists(): return
    candidates={}
    for seed in SEEDS:
        old,now=ranked(args.root,args.method,seed,args.block)
        candidates[str(seed)]=dict(historical=old,current=now,qualifies=qualifies(old,now))
    ready=[int(k) for k,v in candidates.items() if v["qualifies"]]
    seeds=ready if len(ready)>=2 else []
    from scripts.multimodal.mm04_budget import reserve_confirmation
    budget_exhausted=bool(seeds and not reserve_confirmation(args.root,f"B-{args.method}-block{args.block}",40*len(seeds)))
    write_json(out/"screen.json",dict(method=args.method,block=args.block,comparisons=candidates,
                                      confirmation_budget_exhausted=budget_exhausted,
                                      confirm_seeds=[] if budget_exhausted else seeds))


def confirm(args):
    out=args.root/"B"/"review"/args.method/f"block{args.block}"
    screen=load(out/"screen.json")
    if args.seed not in screen["confirm_seeds"]:
        raise ValueError("Not an admitted reload confirmation")
    folder=args.root/"B"/args.method/f"seed{args.seed}"/f"block{args.block}"
    policy=HomeLow.load(folder/"full.pt")
    native_job(args,policy,out/"confirm"/f"seed{args.seed}"/f"{args.index:02d}",args.index,"dev",args.seed,False)


def decide(args):
    out=args.root/"B"/"review"/args.method/f"block{args.block}"
    screen=load(out/"screen.json")
    confirmed={}
    for seed in ([] if args.confirmation_budget_exhausted else screen["confirm_seeds"]):
        row=screen["comparisons"][str(seed)]
        observed=stats(out/"confirm"/f"seed{seed}")
        improved_cases=set(row["current"]["ids"])-set(row["historical"]["ids"])
        if qualifies(row["historical"],observed) and improved_cases.issubset(observed["ids"]):
            confirmed[str(seed)]=observed
    progress_id=None
    if len(confirmed)>=2:
        identity=json.dumps([args.method,args.block,confirmed],sort_keys=True).encode()
        progress_id=hashlib.sha256(identity).hexdigest()
        if 2<=args.block<4:
            for seed in SEEDS:
                marker=args.root/"F"/"extensions"/"B"/args.method/f"seed{seed}"/f"block{args.block+1}.json"
                marker.parent.mkdir(parents=True,exist_ok=True)
                if marker.exists() and load(marker)["progress_id"]!=progress_id:
                    raise ValueError("Continuation already assigned")
                write_json(marker,dict(progress_id=progress_id,source_block=args.block,granted_block=args.block+1))
    extend=bool(progress_id and 2<=args.block<4)
    write_json(out/"decision.json",dict(method=args.method,block=args.block,confirmed=confirmed,
               progress_id=progress_id,confirmation_budget_exhausted=screen["confirmation_budget_exhausted"],
               approved_next_block=extend))
    if args.block>=2 and not extend:
        ledger=[load(out.parent/f"block{b}/decision.json") for b in range(1,args.block+1)]
        for_seed={}
        for seed in SEEDS:
            folder=args.root/"B"/args.method/f"seed{seed}"
            candidates=[load(out.parent/f"block{b}/screen.json")["comparisons"][str(seed)]["current"]
                        for b in range(1,args.block+1)]
            def rank(x):
                return (x["passed"],-x["tracking"],-x["support"],-float(x["drift"] if x["drift"] is not None else 1e10))
            best=max(range(len(candidates)),key=lambda i:rank(candidates[i]))
            retained=[(i,r["confirmed"][str(seed)]) for i,r in enumerate(ledger,1) if str(seed) in r["confirmed"]]
            confirmed_block=max(retained,key=lambda item:rank(item[1]))[0] if retained else None
            for_seed[str(seed)]=dict(latest=str(folder/f"block{args.block}/full.pt"),
                best_measured=str(folder/f"block{best+1}/full.pt"),best_measured_passed=candidates[best]["passed"],
                best_confirmed=str(folder/f"block{confirmed_block}/full.pt") if confirmed_block is not None else None,
                baseline=str(args.root/f"B/legacy/seed{seed}"))
        write_json(out.parent/"closed.json",dict(closed=True,method=args.method,final_block=args.block,
            reason="registered_block_limit" if args.block==4 else "no_confirmed_progress_for_next_block",
            by_seed=for_seed,decision=str(out/"decision.json")))


def reload_all(args):
    out=args.root/"B"/"review"/args.method/f"block{args.block}"
    seeds=load(out/"screen.json")["confirm_seeds"]
    for args.seed in seeds:
        for args.index in range(40):
            confirm(args)
    write_json(out/"reloaded.json",dict(seeds=seeds,confirmation_episodes=40*len(seeds)))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("action",choices=("screen","confirm","reload","decide"))
    ap.add_argument("--root",type=Path,required=True)
    ap.add_argument("--seed",type=int)
    ap.add_argument("--index",type=int,choices=range(40))
    ap.add_argument("--method",choices=("L-BC","L-PPO"),required=True)
    ap.add_argument("--block",type=int,choices=range(1,5),required=True)
    ap.add_argument("--confirmation-budget-exhausted",action="store_true")
    ap.add_argument("--native",type=Path,default=Path(__file__).resolve().parents[2]/".venv/bin/python")
    a=ap.parse_args()
    {"screen":inspect,"confirm":confirm,"reload":reload_all,"decide":decide}[a.action](a)

