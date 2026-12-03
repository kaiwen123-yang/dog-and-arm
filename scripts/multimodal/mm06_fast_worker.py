"""Enable the verified H06 CUDA graph when a new main quantum worker starts."""
import argparse
from pathlib import Path
import runpy
import sys
import torch
from scripts.multimodal.mm05_common import digest,read,write
from scripts.multimodal.mm06_policy import Group06,ROOT
from scripts.multimodal.mm06_fixed_graph import Fixed06

def install(seed,width,method):
    proof=ROOT/"F/performance/graph-readback.json"
    if not proof.is_file():return False
    r=read(proof);parent=read(ROOT/f"H06-common/{seed}/best.json")
    case=next((x for x in r.get("rows",[]) if (x["seed"],x["width"])==(seed,width)),{})
    if not r.get("approved") or not case.get("exact") or not case.get("faster") or case.get("checkpoint_sha256")!=parent["sha256"]:
        return False
    directory=Path(__file__).resolve().parent
    if any(digest(directory/name)!=expected for name,expected in r["source"].items()):return False
    from scripts.multimodal.mm06_transfer_timing import TransferWindow
    transfers=TransferWindow(method,seed)
    eager_observe=Group06.observe;eager_action=Group06.action_for
    @torch.no_grad()
    def observe(group,obs,noise=None):
        if group.device.type!="cuda" or noise is not None:return eager_observe(group,obs,noise)
        if not hasattr(group,"_verified06"):
            group._verified06=Fixed06(group)
            return group._verified06.observe(obs)
        if group._verified06.actor is not group.actor:return eager_observe(group,obs,noise)
        graph=group._verified06
        # The prefix builder re-encodes historical input. Profile only live
        # calls, identified by the current native environment observation.
        if graph.camera is None or not obs or not all("steps" in v for v in obs.values()):return graph.observe(obs)
        key="wrist-exposure" if any(v["image"] is not None for v in obs.values()) else "inter-exposure"
        return transfers.call(key,lambda:graph.observe(obs),graph)
    @torch.no_grad()
    def action_for(group,features,proposals):
        if not hasattr(group,"_verified06"):return eager_action(group,features,proposals)
        graph=group._verified06
        if graph.cmd_graph is None:return graph.action_for(features,proposals)
        return transfers.call("exploration-command",lambda:graph.action_for(features,proposals),graph)
    Group06.observe=Group06.collect_features=observe
    Group06.action_for=action_for
    return True

if __name__=="__main__":
    p=argparse.ArgumentParser(add_help=False);p.add_argument("--seed",type=int,required=True)
    p.add_argument("--worlds",type=int,required=True);p.add_argument("--method",required=True)
    p.add_argument("--block",type=int,required=True);p.add_argument("--target",type=int,required=True)
    args,_=p.parse_known_args()
    used=install(args.seed,args.worlds,args.method)
    name=f"{args.seed}-{args.method}-block{args.block}-{args.target}.json"
    write(ROOT/"F/performance/quantum-runtime"/name,dict(seed=args.seed,method=args.method,block=args.block,target=args.target,
            worlds=args.worlds,optimized=used,implementation_sha=digest(Path(__file__).with_name("mm06_fixed_graph.py")),
            validation=str(ROOT/"F/performance/graph-readback.json"),enable_boundary="new quantum worker process"))
    print("H06 inference", "verified padded16 CUDA graph" if used else "eager padded16",flush=True)
    runpy.run_module("scripts.multimodal.mm06_main",run_name="__main__")

