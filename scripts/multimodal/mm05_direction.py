"""Validate contact/support reward directions in native H8 and screen cloned, budget-matched actors."""
from pathlib import Path
from copy import deepcopy
import numpy as np
import torch
from torch.nn import functional as F
from scripts.multimodal.mm03_a_train import save
from scripts.multimodal.mm04_de_learning import Residual
from scripts.multimodal.mm05_common import *
from scripts.multimodal.mm05_cases import Pool,Group,package,conditions,evaluate,rank,score
from scripts.multimodal.mm05_data import bc_pool
from scripts.multimodal.mm05_rollout import act
from scripts.multimodal.mm05_task import reservation
from scripts.multimodal.mm05_world import OnlineModel


def directions(seed,common,actor,wm):
    dest=ROOT/f"E/{seed}/directions";index=read(ROOT/f"E/{seed}/probes/index.json")
    anchors=index["anchors"]
    extra=ROOT/f"E/{seed}/first-touch/index.json"
    if extra.exists():anchors=anchors+read(extra)["anchors"]
    by={k:[p for p in anchors if p["mode"]==k] for k in ("first_contact","support_loss","bilateral_loaded","release_retreat","no_contact")}
    ordered=[]
    for i in range(max(map(len,by.values()),default=0)):
        for k in by:
            if i<len(by[k]):ordered.append(by[k][i])
    selected=ordered[:32];rows=[]
    # The frozen feature at an anchor belongs to the probed high. Recompute from its true history when needed.
    with Pool(3) as pool:
        for i,anchor in enumerate(selected):
            path=dest/f"{i:02d}.json"
            if path.exists():rows.append(read(path));continue
            g=Group(common["identity"])
            cp=torch.load(anchor["policy"],map_location="cpu",weights_only=False)
            before=pool.rpc({k:("resume",anchor["native"]) for k in range(3)})
            # A0 and A1 vary only in their actuator. All high histories here were acquired under the recorded prior actions.
            for key,v in cp["state"].items():
                target=getattr(g,key)
                if key in ("hidden","aug_hidden"):target[:,:3]=v.to(target.device).expand(-1,3,-1)
                elif torch.is_tensor(target):target[:3]=v.to(target.device)
                else:target[:3]=v
            feat={k:cp["feature"] for k in before}
            s=torch.as_tensor(cp["feature"]["state"],device="cuda")[None].float()
            b=torch.as_tensor(cp["feature"]["base"],device="cuda")[None].float()
            delta=torch.zeros_like(b,requires_grad=True)
            grad=torch.autograd.grad(wm.returns(actor,s,b,delta).sum(),delta)[0]
            direction=(.04*grad/grad.norm().clamp_min(1e-8)).detach()
            pred=[float(wm.returns(actor,s,b,direction*z).detach()) for z in (-1,0,1)]
            rewards=np.zeros(3);paid=np.zeros(3,np.int64);discount=np.ones(3)
            for t in range(8):
                if not before:break
                inputs=act(g,feat,list(before),np.random.default_rng(0),False,actor)
                if t==0:
                    raw=torch.zeros(16,9,device="cuda")
                    for k in before:raw[k]=actor.compose(s,b,direction*(k-1))[0]
                    hi=raw*g.scale;h=torch.as_tensor(g.hist,device="cuda");p=torch.as_tensor(g.prev,device="cuda")
                    controls=torch.cat((g.low(h,p,hi[:,:2]),hi[:,2:]),1).clamp(-1,1).detach().cpu().numpy()
                    for k in inputs:inputs[k]["action"]=controls[k]
                after=pool.rpc({k:("step",x["action"]) for k,x in inputs.items()})
                feat=g.observe(after)
                for k,o in list(before.items()):
                    nxt=after[k];n=nxt["steps"]-o["steps"];paid[k]+=n
                    rewards[k]+=discount[k]*sum(terms(o,nxt,inputs[k]["action"],anchor["goal"]).values())
                    discount[k]*=GAMMA**(n/10.)
                    if nxt["done"]:del after[k]
                before=after
            record=dict(anchor=anchor["native"],mode=anchor["mode"],predicted=pred,native=rewards.tolist(),
                  native_substeps=paid.tolist(),agreement=bool(np.sign(pred[2]-pred[0])==np.sign(rewards[2]-rewards[0]) and rewards[2]!=rewards[0]))
            write(path,record);rows.append(record)
    critical=[r for r in rows if r["mode"] in ("first_contact","bilateral_loaded","support_loss")]
    positive=bool(any(r["mode"]=="support_loss" for r in critical) and any(r["mode"]!="support_loss" for r in critical) and
                  sum(r["agreement"] for r in critical)>len(critical)/2)
    return dict(cases=rows,critical_positive=positive,native_substeps=sum(sum(r["native_substeps"]) for r in rows))


def screen():
    parent=read(ROOT/"D/CUR-block2.json")
    result={}
    lost_attempt=ROOT/"E/screen-recovery/original-attempt.json"
    decision=ROOT/"E/screen-recovery/decision.json"
    # Unaffected registered arms run first. Only the lost matched clone needs a budget decision.
    order=(*SEEDS[1:],SEEDS[0]) if lost_attempt.exists() else SEEDS
    for seed in order:
        src=parent["parents"][str(seed)]
        if digest(src["checkpoint"])!=src["sha256"]:raise ValueError("Changed CUR block 2")
        cp=torch.load(src["checkpoint"],map_location="cpu",weights_only=False)
        wm=OnlineModel(seed);dim=wm.model.dim
        a=Residual(dim).cuda();a.load_state_dict(cp["actor_weights"]);a.yaw_limit=1
        direc=directions(seed,cp,a,wm)
        common,membership=bc_pool(cp["identity"],seed,2);four={}
        branches=("H8","no-WM") if lost_attempt.exists() and seed==1701 else ("no-WM","H8")
        for branch in branches:
            loc=ROOT/f"E/{seed}/pair/{branch}";loc.mkdir(parents=True,exist_ok=True)
            file=loc/"deploy.pt";a0=deepcopy(a)
            if seed==1701 and branch=="no-WM" and lost_attempt.exists() and not file.exists():
                import time
                while not decision.is_file():time.sleep(3)
                recovery=read(decision)
                if recovery["choice"]=="retain_original_cap":
                    four[branch]=None
                    break
                if recovery["choice"]!="replace_lost_clone" or recovery["extra_BC_max"]!=256:
                    raise ValueError("Invalid replacement allowance")
            opt=torch.optim.Adam(a0.parameters(),lr=.0001);opt.load_state_dict(cp["learner"]["a_opt"])
            g=torch.Generator(device="cuda").manual_seed(seed+55)
            if not file.exists():
                full=loc/"screen-progress.pt";intent=loc/"screen-intent.json"
                if not full.exists():
                    save(full,dict(updates=0,actor=a0.state_dict(),optimizer=opt.state_dict(),draw=g.get_state(),
                                   parent_sha=src["sha256"],members=membership))
                state=torch.load(full,map_location="cpu",weights_only=False)
                if state["parent_sha"]!=src["sha256"] or state["members"]!=membership:raise ValueError("Screen parent/members changed")
                a0.load_state_dict(state["actor"]);opt.load_state_dict(state["optimizer"]);g.set_state(state["draw"])
                if intent.exists() and read(intent)["step"]>state["updates"]:raise RuntimeError("Unacknowledged screening optimizer step")
                for step in range(state["updates"]+1,257):
                    write(intent,dict(step=step))
                    i=torch.randint(len(common["state"]),(256,),device="cuda",generator=g)
                    s,b,l=[common[k][i] for k in ("state","base","label")]
                    loss=F.smooth_l1_loss(a0.compose(s,b),l,beta=.05);opt.zero_grad(set_to_none=True);loss.backward()
                    torch.nn.utils.clip_grad_norm_(a0.parameters(),10);opt.step()
                    if branch=="H8":
                        term=-.05*wm.returns(a0,s,b).mean();opt.zero_grad(set_to_none=True);term.backward()
                        torch.nn.utils.clip_grad_norm_(a0.parameters(),10);opt.step()
                    save(full,dict(updates=step,actor=a0.state_dict(),optimizer=opt.state_dict(),draw=g.get_state(),
                                   parent_sha=src["sha256"],members=membership))
                save(file,dict(identity=cp["identity"],actor_weights=a0.state_dict(),optimizer=opt.state_dict(),parent=src,BC=256,
                      model_derived_updates=256*int(branch=="H8"),same_BC_members=membership))
            rs=evaluate(file,loc/"development",conditions(DEV),"dev","E-"+branch,3,"all")
            four[branch]=score(rs)
        if four.get("no-WM") is None:
            result[str(seed)]=dict(positive=None,direction=direc,pair=four,reason="Matched control unavailable; original cap retained")
            continue
        b,m=four["no-WM"],four["H8"]
        qualified=direc["critical_positive"] and m["success"]>=b["success"] and m["ordered_events"]>=b["ordered_events"] and (
            m["ordered_events"]>b["ordered_events"] or m["p95_station_m"]<=.8*b["p95_station_m"])
        if qualified and reservation(f"E-{seed}",1):
            loc=ROOT/f"E/{seed}/pair/H8"
            first=[read(loc/f"development/{i:03d}/result.json") for i in range(8)]
            best=max(range(8),key=lambda i:first[i]["ordered_event_count"])
            rep=evaluate(loc/"deploy.pt",loc/"confirmation",[conditions(DEV)[best]],"reload","E-H8",1)[0]
            qualified=rep["events"]==first[best]["events"] and rep["physics_steps"]==first[best]["physics_steps"]
        else:qualified=False
        result[str(seed)]=dict(positive=qualified,direction=direc,pair=four)
    write(ROOT/"E/admission.json",dict(seeds=result,admitted=sum(x["positive"] is True for x in result.values())>=2))
