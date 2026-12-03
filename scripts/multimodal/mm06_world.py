"""Same-CUR2 H8 paired physics and matched Q+BC screens. No separate H8 optimizer step."""
import argparse
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
import numpy as np
import torch

from scripts.multimodal.mm03_a_train import save
from scripts.multimodal.mm05_common import DEV,SEEDS,digest,read,write
from scripts.multimodal.mm05_native import read_snapshot
from scripts.multimodal.mm06_contact import collect,startup
from scripts.multimodal.mm06_dynamics import ContactModel,KEYS,dataset,fit
from scripts.multimodal.mm06_eval import ROOT,conditions,evaluate,reserve,lock
from scripts.multimodal.mm06_native import World
from scripts.multimodal.mm06_reward import reward

CRITICAL=("first_touch","bilateral_loaded","support_or_slip")


def tensors(c):
    return {k:torch.as_tensor(c[k],device="cuda").float().unsqueeze(0) for k in KEYS}


def directions(seed,group,actor,model,sealed):
    dest=ROOT/f"E/{seed}/directions"
    by=defaultdict(list)
    for file in sealed["episodes"]:
        a=read(file)["anchor"]
        if a:by[a["mode"]].append(a)
    anchors=[]
    for idx in range(max(map(len,by.values()),default=0)):
        for m in (*CRITICAL,"release_exit","no_contact"):
            if idx<len(by[m]):anchors.append(by[m][idx])
    results=[]
    for i,a in enumerate(anchors[:32]):
        path=dest/f"{i:02d}.json"
        if path.exists():
            results.append(read(path));continue
        cp=torch.load(a["group"],map_location="cpu",weights_only=False)
        ctx=tensors(cp["context"]);delta=torch.zeros((1,9),device="cuda",requires_grad=True)
        g=torch.autograd.grad(model.returns(ctx,actor,delta).sum(),delta)[0]
        perturb=.04*g.detach()/g.norm().detach().clamp_min(1.e-8)
        snap=read_snapshot(a["native"])
        predicted=[];native=[];paid=[];abnormal=False
        intent=path.with_suffix(".started")
        if intent.exists():raise RuntimeError(f"Interrupted direction comparison at {path}")
        write(intent,dict(anchor=a,maximum=3*8*10))
        for sign in (-1,0,1):
            predicted.append(float(model.returns(ctx,actor,sign*perturb).detach()))
            w=World(snap["job"]);before=w.restore(snap)
            if before["done"]:
                abnormal=True;native.append(None);paid.append(0);continue
            group.restore(cp["group"]);f=cp["feature"];total=0.;discount=1.;n=0
            for t in range(8):
                if t==0:
                    cmd=group.action_for({0:f},{0:(f["proposal"]+sign*perturb.detach().cpu().numpy()[0]).clip(-1,1)})[0]
                else:cmd=f
                after=w.step(cmd["action"])
                r,d,_=reward(before,after);total+=discount*r;discount*=d;n+=after["steps"]-before["steps"]
                before=after
                if after["done"]:break
                f=group.observe({0:after})[0]
            native.append(total);paid.append(n)
        mdiff=predicted[2]-predicted[0]
        same=not abnormal and abs(mdiff)>1.e-8 and abs(native[2]-native[0])>1.e-8 and (mdiff>0)==(native[2]>native[0])
        rec=dict(anchor=a,model=predicted,native=native,branches=["negative","zero_parent","positive"],
                 substeps=paid,already_terminal=abnormal,agreement=bool(same))
        write(path,rec);results.append(rec)
    modes={}
    for m in CRITICAL:
        group_rows=[r for r in results if r["anchor"]["mode"]==m and not r["already_terminal"]]
        modes[m]=dict(n=len(group_rows),correct=sum(r["agreement"] for r in group_rows))
    good=all(v["n"] and 2*v["correct"]>v["n"] for v in modes.values())
    output=dict(critical_mode_direction_majorities=modes,qualified=good,substeps=sum(sum(x["substeps"]) for x in results),
                cases=results,parent_sha256=sealed["parent_sha256"])
    write(dest/"summary.json",output);return output


@lru_cache(3)
def h8_model(seed):
    from scripts.multimodal.mm06_main import package
    folder=ROOT/f"E/{seed}"
    sealed=read(folder/"collection/sealed.json")
    ck=torch.load(folder/"fit-state.pt",weights_only=False,map_location="cpu")
    if ck["parent"]!=sealed["parent_sha256"] or digest(sealed["parent"])!=ck["parent"]:raise ValueError("H8 parent drift")
    grp,_,_=package(sealed["parent"])
    data,tr,_=dataset(sealed)
    model=ContactModel(grp,len(ck["scales"]),ck["scales"]).cuda()
    model.body.load_state_dict(ck["body"]);model.visual_bridge.load_state_dict(ck["bridge"])
    return model.requires_grad_(False).eval(),{k:data[k] for k in KEYS},tr


def actor_term(seed,actor,batch):
    model,data,tr=h8_model(seed)
    # Q and BC use their own registered rows. H8 uses the retained legal context of a measured contact boundary.
    # Choose starts deterministically from the sampled replay state, without a separate unsaved RNG.
    key=(batch["state"][:,:8].detach()*32768).long()
    coeff=key.new_tensor([3,7,11,17,23,29,37,43])
    ids=tr[(key*coeff).sum(1).remainder(len(tr))]
    ret=model.returns({k:data[k][ids] for k in KEYS},actor)
    return -.1*ret.mean()/(ret.detach().abs().mean()+.001)


def screen(seed,parent,group,actor,direction):
    from scripts.multimodal.mm06_common_bc import BCPool
    from scripts.multimodal.mm06_learner import Learner,Replay
    root=ROOT/f"E/{seed}"
    full=torch.load(parent.with_name("full.pt"),map_location="cpu",weights_only=False)
    prototype=torch.load(parent,map_location="cpu",weights_only=False)
    rp=Replay(full["replay"]);bc=BCPool(seed,block=2,device="cuda")
    results={}
    for branch in ("no-WM","H8"):
        folder=root/"pair"/branch
        folder.mkdir(parents=True,exist_ok=True)
        ck=folder/"training.pt";dst=folder/"deploy.pt"
        rng=np.random.default_rng(seed+573);it=0
        privdim=read(Path(full["replay"][-1][0])/"schema.json")["priv"][0]
        learner=Learner(actor,group.dim,privdim,seed);learner.load(full["learner"])
        # This paired diagnostic freezes both critics and their targets. Only one joint actor step is paid.
        learner.soft_update=lambda: None
        if ck.exists():
            st=torch.load(ck,map_location="cpu",weights_only=False)
            if st["parent"]!=digest(parent):raise ValueError("Screen parent changed")
            learner.load(st["learner"]);rng.bit_generator.state=st["rng"];it=st["updates"]
        intent=folder/"training-intent.json"
        if intent.exists() and read(intent)["step"]>it:raise RuntimeError("Unreconciled paid screen update")
        for step in range(it,256):
            b=rp.batch(rng);labels=bc.batch(step)
            write(intent,dict(step=step+1))
            learner.joint(b,labels,(lambda actor,b:actor_term(seed,actor,b)) if branch=="H8" else None)
            save(ck,dict(learner=learner.pack(),updates=step+1,rng=rng.bit_generator.state,parent=digest(parent)))
        if not dst.exists():
            save(dst,prototype|dict(actor_weights=learner.actor.state_dict(),screen_branch=branch,
                                     screen_parent_sha256=digest(parent)))
        suite=evaluate(dst,folder/"dev",conditions(DEV),"wm-screen","M06-screen-"+branch,seed,2,width=1)
        results[branch]=suite
    no,wm=(results[k] for k in ("no-WM","H8"))
    baseline=[read(p) for p in no["cases"]];challenge=[read(p) for p in wm["cases"]]
    def prefix(a,b):return min(a["ordered_event_count"],4)>=min(b["ordered_event_count"],4)
    def gain(a,b):
        return a["ordered_event_count"]>b["ordered_event_count"] or a["constraint_valid_grip_open_deg"]>b["constraint_valid_grip_open_deg"]+1.e-5
    wins=[i for i,(a,b) in enumerate(zip(challenge,baseline)) if gain(a,b)]
    preserve=all(prefix(a,b) and a["ordered_event_count"]>=b["ordered_event_count"] for a,b in zip(challenge,baseline))
    verified=[]
    if direction["qualified"] and preserve and wins:
        for i in wins[:4]:
            if not reserve(f"E/{seed}/matched/{i}",1,world=True):break
            check=evaluate(wm["policy"],root/f"confirmation/{i}",[wm["conditions"][i]],"wm-confirm","M06-screen-H8",seed,2,width=1)
            verified.append(gain(read(check["cases"][0]),baseline[i]))
    return dict(seed=seed,parent_sha256=digest(parent),direction=direction["critical_mode_direction_majorities"],
                direction_qualified=direction["qualified"],prefix_retained=preserve,improved_locked_cells=wins,
                confirmations=verified,admissible=bool(verified and any(verified)),
                Q_updates=0,actor_optimizer_steps=512,BC_uses=512,H8_backwards=256,
                branch_results={name:dict(cases=v["cases"],selection_tuple=v["selection_tuple"]) for name,v in results.items()})


def seed_run(seed):
    from scripts.multimodal.mm06_main import package
    folder=ROOT/f"E/{seed}"
    with lock(folder/"seed.lock"):
        if (folder/"screen.json").exists():return
        sealed=collect(seed);parent=Path(sealed["parent"]);group,actor,_=package(parent)
        if not any(read(f)["rows"] for f in sealed["episodes"]):
            write(folder/"fit.json",dict(updates=0,bridge_updates=0,coverage=sealed["coverage"],reason="No nonterminal legal parent continuations"))
            write(folder/"screen.json",dict(seed=seed,admissible=False,reason="No nonterminal legal parent continuations",metrics=None))
            return
        wm,data,tr=fit(seed,group,sealed)
        del data,tr
        test=directions(seed,group,actor,wm,sealed)
        del wm
        write(folder/"screen.json",screen(seed,parent,group,actor,test))


def admission():
    seeds=[read(ROOT/f"E/{s}/screen.json") for s in SEEDS]
    n=sum(x["admissible"] for x in seeds)
    write(ROOT/"E/admission.json",dict(admitted=n>=2,qualified_seeds=n,screening=seeds,
         rejected_branch_scores=None,main_branch_initialization="unscreened CUR2 + frozen registered H8 when admitted"))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["seed","admission","startup"]);p.add_argument("--seed",type=int,choices=SEEDS)
    a=p.parse_args()
    if a.action=="seed":
        if a.seed is None:p.error("--seed required")
        seed_run(a.seed)
    elif a.action=="admission":admission()
    else:startup()
