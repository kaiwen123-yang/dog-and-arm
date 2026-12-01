"""Current-student world model, causal H8 imagination and native-forward surrogate-Jacobian CF32."""
from collections import Counter, defaultdict
from pathlib import Path
import os
import json
import pickle
import subprocess
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scripts.multimodal.mm03_b import REPO,emit,freeze_file
from scripts.multimodal.mm03_c_native import send,receive
from scripts.multimodal.mm04_de_learning import Frozen,Learner,SCALE,net
from scripts.multimodal.mm04_de_common import frames,current_bc
from scripts.multimodal.mm04_de import dest,read,save,spec,offline,Lane,evalset,DEV

EXTRA_SCALE=np.array([.10,.10,.10,100,100,100,100,20,20,.5,.5,.3,.3,.3,1,1],np.float32)

class Native:
    def __init__(self):
        self.p=subprocess.Popen([os.getenv("MM04_NATIVE_PYTHON",str(REPO/".venv/bin/python")),"-u","-m","scripts.multimodal.mm04_e_native"],
            cwd=REPO,stdin=subprocess.PIPE,stdout=subprocess.PIPE)
    def call(self,name,payload):
        send(self.p.stdin,(name,payload))
        return receive(self.p.stdout)
    def close(self):
        try: send(self.p.stdin,None)
        except BrokenPipeError: pass
        self.p.wait()

def pool(a):
    out=dest(a)
    previous=dest(a,"main","M-BC",a.block) if a.block else dest(a,"r59","r59",0)
    by=defaultdict(list)
    for result in sorted((previous/"episodes").glob("ep*/result.json")):
        ep=result.parent/"episode"
        if not (ep/"metadata.json").exists(): continue
        meta=read(ep/"metadata.json")
        if meta["split"]!="train" or read(result)["evaluation"]: continue
        ph=np.load(ep/"judge_phase.npy",mmap_mode="r")
        source=np.load(ep/"execution_source.npy",mmap_mode="r")
        finger=np.load(ep/"contact.npy",mmap_mode="r")
        wheels=np.load(ep/"wheel_load.npy",mmap_mode="r")
        for file in sorted(ep.parent.glob("anchor-*.pkl")):
            t=int(file.stem.split("-")[-1])
            if source[t] or t+1>=len(ph): continue
            forces=finger[max(t-1,0)] if t else np.zeros(2)
            supported=(wheels[max(t-1,0)]>meta["physical_config"]["wheel_threshold_n"]) if t else np.ones(4,bool)
            mode=("support_loss" if not supported.all() else "release" if ph[t]>=6 and not max(forces) else
                  "bilateral_loaded" if min(forces)>.01 else "first_contact" if max(forces)>.01 else "no_contact")
            by[(int(ph[t])//2,mode)].append(dict(path=str(file),episode=str(ep),tick=t,scene=meta["scene_id"],
                group=int(ph[t])//2,mode=mode))
    scenes=sorted({x["scene"] for rows in by.values() for x in rows})
    if len(scenes)<2: raise FileNotFoundError("E needs current student snapshots from two disjoint training scenes")
    membership=out/"members.json"
    if membership.exists(): picks=read(membership)
    else:
        rng=np.random.default_rng(a.seed+17*a.block)
        for group in by.values(): rng.shuffle(group)
        picks=[]
        while any(by.values()) and len(picks)<384:
            for group in by.values():
                if group and len(picks)<384: picks.append(group.pop())
        freeze_file(membership,picks)
    valid_scene=sorted({x["scene"] for x in picks})[-1]
    emit(out/"actual.json",dict(state="completed",anchors=len(picks),latest_fraction=1.0,
        phase_groups={str(i):sum(x["group"]==i for x in picks) for i in range(6)},
        modes=dict(Counter(x["mode"] for x in picks)),heldout_scene=valid_scene,physics_substeps=0,extra_recovery_substeps=0))

class Dynamics(nn.Module):
    def __init__(self):
        super().__init__()
        self.model=net(96+52+48+23,52+48+16*2)
        self.bridge=nn.Sequential(nn.Linear(48,64),nn.SiLU(),nn.Linear(64,48))
    def forward(self,h,p,vis,raw):
        dp,dv,aux,logvar=self.model(torch.cat((h,p,vis,raw),1)).split((52,48,16,16),1)
        return p+dp,vis+self.bridge(dv),aux,logvar.clamp(-4,3)

def tensor(v,a): return torch.as_tensor(np.asarray(v),device=a.device,dtype=torch.float32)
def arr(ep,k): return np.load(ep/(k+".npy"),mmap_mode="r")

def data(a,base):
    out=dest(a,"model","shared")
    file=out/"data.pt"
    if file.exists(): return torch.load(file,map_location="cpu",weights_only=False)
    pf=dest(a,"anchors","shared")
    members=read(pf/"members.json")
    hold=read(pf/"actual.json")["heldout_scene"]
    by=defaultdict(list)
    for m in members: by[m["episode"]].append(m)
    arrays=defaultdict(list); starts=[]; recovery_steps=0
    native=Native()
    try:
        for name,entries in by.items():
            ep=Path(name); meta=read(ep/"metadata.json")
            ep_scene=meta["scene_id"]
            where={r["tick"]:r for r in entries}
            keys=("action_clipped","qvel","wheel_load","contact","object_state","substeps","execution_source")
            raw,vel,wheels,fingers,obj,substeps,sources=[arr(ep,k) for k in keys]
            for t,s,b,age in frames(base,ep):
                p=(base.h[0,-1].cpu().numpy()-base.belief.enc.proprio_mean.cpu().numpy())/base.belief.enc.proprio_std.cpu().numpy()
                p=np.clip(p,-10,10)
                visual=base.belief.visual[0].cpu().numpy()
                if t and substeps[t-1]==10 and not sources[t-1]:
                    features=np.r_[vel[t,:3],wheels[t-1],fingers[t-1],obj[t],int(t==len(raw) and not meta["success"]),float((abs(raw[t-1])>=.999).any())]/EXTRA_SCALE
                    for k,x in zip(("h","p","v","act","np","nv","target","heldout"),(*old,raw[t-1],p,visual,features,ep_scene==hold),strict=True): arrays[k].append(x)
                old=(s,p,visual)
                if t not in where: continue
                record=where[t]
                target_file=out/"recovery"/(ep.parent.name+"-"+str(t)+".npz")
                if target_file.exists():
                    with np.load(target_file) as blob: targets=blob["targets"]; integral=int(blob["steps"])
                else:
                    reservation=target_file.with_suffix(".reservation.json")
                    if reservation.exists(): raise RuntimeError(f"Outstanding physical recovery reservation {reservation}")
                    emit(reservation,dict(anchor=record["path"],max_control=32,substeps_reserved=320))
                    targets,integral=native.call("recovery",record["path"])
                    np.savez(target_file.with_suffix(".part.npz"),targets=targets,steps=integral)
                    os.replace(target_file.with_suffix(".part.npz"),target_file)
                if not 0<integral<=320: raise AssertionError(integral)
                recovery_steps+=integral
                starts.append(dict(**record,h=s,base=b,vis=visual,text=base.belief.text[0].cpu().numpy(),age=age,
                    hist=base.h[0].cpu().numpy().copy(),acts=base.a[0].cpu().numpy().copy(),targets=targets/EXTRA_SCALE,heldout=ep_scene==hold))
    finally: native.close()
    payload=dict(rows={k:np.asarray(v) for k,v in arrays.items()},anchors=starts,recovery_steps=recovery_steps)
    save(file,payload)
    return payload

def model(a,base):
    out=dest(a)
    d=data(a,base); r=d["rows"]
    wm=Dynamics().to(a.device)
    previous=dest(a,"model","shared",a.block-1)/"model.pt"
    if a.block: wm.load_state_dict(torch.load(previous,map_location=a.device,weights_only=False)["wm"])
    optim=torch.optim.AdamW(wm.model.parameters(),lr=.0003)
    bridge_opt=torch.optim.Adam(wm.bridge.parameters(),lr=.0003)
    rng=np.random.default_rng(a.seed+a.block)
    train=np.flatnonzero(~r["heldout"])
    val=np.flatnonzero(r["heldout"])
    if not len(train) or not len(val): raise ValueError("Empty split")
    device_rows={k:tensor(v,a) for k,v in r.items() if k!="heldout"}
    nw=2000 if a.block else 4000
    nb=0 if a.block else 600
    ck=out/"model.pt"
    begin=0
    if ck.exists():
        state=torch.load(ck,map_location=a.device,weights_only=False)
        wm.load_state_dict(state["wm"]);optim.load_state_dict(state["optim"]);bridge_opt.load_state_dict(state["bridge"])
        begin=state["step"];rng.bit_generator.state=state["rng"]
    def loss(ids):
        b={k:v[ids] for k,v in device_rows.items()}
        p,v,aux,lv=wm(b["h"],b["p"],b["v"],b["act"])
        return F.smooth_l1_loss(p,b["np"])+F.mse_loss(v,b["nv"])+(.5*((aux-b["target"]).square()*(-lv).exp()+lv)).mean()
    for step in range(begin,nw+nb):
        bridge=step>=nw
        wm.model.requires_grad_(not bridge);wm.bridge.requires_grad_(bridge)
        opt=bridge_opt if bridge else optim
        opt.zero_grad(set_to_none=True)
        objective=loss(rng.choice(train,256));objective.backward()
        nn.utils.clip_grad_norm_(wm.parameters(),10.);opt.step()
        if (step+1)%200==0 or step+1==nw+nb:
            save(ck,dict(wm=wm.state_dict(),optim=optim.state_dict(),bridge=bridge_opt.state_dict(),step=step+1,rng=rng.bit_generator.state,identity=spec(a)))
            with torch.no_grad(): held=float(loss(val[:1024]))
            emit(out/"actual.json",dict(state="completed" if step+1==nw+nb else "running",wm_updates=min(nw,step+1),
                bridge_updates=max(0,step+1-nw),heldout_loss=held,train_rows=len(train),heldout_rows=len(val),
                extra_recovery_substeps=d["recovery_steps"],checkpoint=str(ck)))
            if step+1<nw+nb and (a.root/"F/yield"/os.environ.get("MM04_JOB_NAME",f"E-model-{a.seed}")).is_file(): raise SystemExit(75)

class Objective:
    def __init__(self,a,base,kind):
        self.a,self.base,self.kind=a,base,kind
        self.wm=Dynamics().to(a.device).eval().requires_grad_(False)
        src=dest(a,"model","shared")
        self.wm.load_state_dict(torch.load(src/"model.pt",map_location=a.device,weights_only=False)["wm"])
        self.anchors=torch.load(src/"data.pt",map_location="cpu",weights_only=False)["anchors"]
        self.train=[x for x in self.anchors if not x["heldout"]]
        self.native=Native() if kind=="CF32-current" else None
        self.substeps=self.queries=0
        base.belief.model.requires_grad_(False)
        base.belief.enc.requires_grad_(False)
        base.low.requires_grad_(False)

    def close(self):
        if self.native:self.native.close()

    def rollout(self,actor,idx,delta=0.,fixed=None,force_native=False):
        from scripts.multimodal.mm04_c import encode_input
        rng=np.random.default_rng([self.a.seed,self.a.block,idx,930])
        anchors=fixed or [self.train[i] for i in rng.integers(len(self.train),size=8)]
        def field(k): return tensor(np.stack([r[k] for r in anchors]),self.a)
        h,v,text,hist,acts,b=map(field,("h","vis","text","hist","acts","base"))
        enc=self.base.belief.enc
        scale=tensor(SCALE,self.a)
        age=field("age")[:,None]
        alive=torch.ones(len(anchors),device=self.a.device,dtype=torch.bool)
        objective=0.;denom=0
        horizon=32 if self.kind=="CF32-current" else 8
        use_native=self.native is not None and (self.kind=="CF32-current" or force_native)
        if use_native:self.native.call("reset",[x["path"] for x in anchors])
        for t in range(horizon):
            valid=alive & torch.tensor([t<len(r["targets"]) for r in anchors],device=h.device)
            if not bool(valid.any()):break
            high=actor.compose(h,b,delta if t==0 else 0.)*scale
            low=self.base.low(hist,acts,high[:,:2])
            raw=torch.cat((low,high[:,2:]),1).clamp(-1,1)
            p=(hist[:,-1]-enc.proprio_mean)/enc.proprio_std
            pn,vn,aux,_=self.wm(h,p.clamp(-10,10),v,raw)
            should_expose=age+.02>=.1-1.e-6
            nextv=torch.where(should_expose,vn,v)
            nextp=pn*enc.proprio_std+enc.proprio_mean
            if use_native:
                ids=torch.where(valid)[0].tolist()
                responses=self.native.call("step",{i:raw[i].detach().cpu().numpy() for i in ids})
                # True native forward, differentiable model Jacobian backward.
                observed_p=nextp.detach().clone(); observed_v=nextv.detach().clone(); observed_aux=aux.detach().clone()
                for i,r in responses.items():
                    self.substeps+=r["substeps"]
                    observed_p[i]=tensor(r["p"],self.a)
                    if r["image"] is not None: observed_v[i]=enc.encode_visual(*(torch.as_tensor(x,device=h.device)[None] for x in r["image"]))[0]
                    observed_aux[i]=tensor(r["extras"]/EXTRA_SCALE,self.a)
                    alive[i]=not r["done"]
                nextp=nextp+(observed_p-nextp).detach()
                nextv=nextv+(observed_v-nextv).detach()
                aux=aux+(observed_aux-aux).detach()
            targets=tensor(np.stack([r["targets"][min(t,len(r["targets"])-1)] for r in anchors]),self.a)
            cost=F.smooth_l1_loss(aux,targets,reduction="none").mean(1)
            objective=objective+(cost*valid).sum();denom+=int(valid.sum())
            self.queries+=len(anchors)
            age=torch.where(should_expose,0.,age+.02)
            inp=encode_input(enc,nextv,text,nextp,raw,age,torch.ones_like(age))
            high,hseq,_,_,_=self.base.belief.model.sequence(inp[:,None],h.unsqueeze(0))
            h=hseq[:,0];b=high[:,0]/scale;v=nextv
            hist=torch.cat((hist[:,1:],nextp[:,None]),1);acts=torch.cat((acts[:,1:],raw[:,None]),1)
        return .1*objective/max(denom,1)

_ACTIVE={}
def main_term(a,base,learner,idx):
    if id(a) not in _ACTIVE:
        gate=read(a.root/"E/admission.json")
        if not gate.get("admitted") or gate.get("selected") not in ("H8-current","CF32-current"):raise ValueError("WM not admitted")
        _ACTIVE[id(a)]=Objective(a,base,gate["selected"])
    obj=_ACTIVE[id(a)]
    return obj.rollout(learner.actor,idx)

def probe(a,base):
    out=dest(a); identity=spec(a)
    if a.variant not in ("no-WM","H8-current","CF32-current"):raise ValueError(a.variant)
    learner=Learner(96,a.device)
    bc=current_bc(a,base,identity,offline(a,base,identity))
    valid=np.flatnonzero(bc["valid"])
    objective=None if a.variant=="no-WM" else Objective(a,base,a.variant)
    ck=out/"latest.pt"; step0=0
    if ck.exists():
        st=torch.load(ck,map_location=a.device,weights_only=False);learner.load(st["learning"]);step0=st["step"]
        if objective: objective.substeps,objective.queries=st["native_substeps"],st["model_queries"]
    try:
        for step in range(step0,512):
            ids=np.random.default_rng([a.seed,step,710]).choice(valid,256)
            reservation=out/f"updates/{step+1:04d}.json"
            if reservation.is_file():raise RuntimeError(f"Existing optimization intent without its checkpoint: {reservation}")
            emit(reservation,dict(step=step+1,bc=1,cf_substeps_reserved=8*32*10 if a.variant=="CF32-current" else 0))
            aux=objective.rollout(learner.actor,step) if objective else None
            metrics=learner.bc_step(*(tensor(bc[k][ids],a).clamp(-1,1) if k=="label" else tensor(bc[k][ids],a) for k in ("state","base","label")),aux)
            if metrics:
                with (out/"applied.jsonl").open("a") as f:f.write(json.dumps(dict(step=step+1,**metrics))+"\n")
            save(ck,dict(schema="MM04-E-residual-v1",identity=identity,learning=learner.pack(),step=step+1,
                     native_substeps=objective.substeps if objective else 0,model_queries=objective.queries if objective else 0))
            if (step+1)%16==0:
                emit(out/"actual.json",dict(state="running",bc_updates=step+1,cf_native_substeps=objective.substeps if objective else 0,
                                           model_queries=objective.queries if objective else 0))
    finally:
        if objective:objective.close()
    lane=Lane(a,base,learner,np.random.default_rng(a.seed))
    try: cases=evalset(a,lane,out,ck,DEV)
    finally:lane.close()
    emit(out/"actual.json",dict(state="completed",bc_updates=512,cf_native_substeps=objective.substeps if objective else 0,
        model_queries=objective.queries if objective else 0,development=str(out/"development.json"),checkpoint=str(ck),
        max_ordered_events=max(len(x["events"]) for x in cases)))

def direction(a,base):
    """One selected objective, three true-physics branches per state and a shared 48-state cap."""
    identity=spec(a)
    if a.variant not in ("H8-current","CF32-current"): raise ValueError(a.variant)
    folder=dest(a)
    freeze_file(a.root/"E"/f"direction-choice-{a.seed}.json",dict(method=a.variant,block=a.block))
    learner=Learner(96,a.device)
    pack=torch.load(dest(a,"probe",a.variant)/"latest.pt",map_location=a.device,weights_only=False)
    if pack["identity"]!=identity: raise ValueError("selection identity mismatch")
    learner.load(pack["learning"])
    objective=Objective(a,base,a.variant)
    if objective.native is None: objective.native=Native()
    rows=[]
    try:
        for mode in ("no_contact","first_contact","bilateral_loaded","support_loss"):
            candidates=[x for x in objective.anchors if x["mode"]==mode and x["heldout"]][:4]
            for j,record in enumerate(candidates):
                where=folder/mode/f"{j}.json"
                if where.exists():rows.append(read(where));continue
                reserve=where.with_suffix(".reserve")
                if reserve.exists(): raise RuntimeError(f"Unsettled native direction run {reserve}")
                emit(reserve,dict(branches=3,substeps_max=960,path=record["path"]))
                start=objective.substeps
                scale=(.025,.10)[j%2]
                perturb=torch.zeros((1,9),device=a.device,requires_grad=True)
                expected=objective.rollout(learner.actor,0,perturb,[record])
                grad,=torch.autograd.grad(expected,perturb)
                if a.variant=="CF32-current": physical0=float(expected.detach())
                else:
                    with torch.no_grad():physical0=float(objective.rollout(learner.actor,0,0.,[record],True))
                vector=(grad/(grad.norm()+1.e-9)).detach()
                with torch.no_grad():
                    plus=float(objective.rollout(learner.actor,0,scale*vector,[record],True))
                    minus=float(objective.rollout(learner.actor,0,-scale*vector,[record],True))
                row=dict(path=record["path"],mode=mode,scale=scale,gradient_norm=float(grad.norm()),
                    predicted=float(expected.detach()),actual=[physical0,plus,minus],agrees=minus<plus,
                    substeps=objective.substeps-start)
                emit(where,row);rows.append(row)
    finally:objective.close()
    emit(folder/"actual.json",dict(state="completed",cases=rows,native_substeps=sum(r["substeps"] for r in rows),
                                   missing=[m for m in ("no_contact","first_contact","bilateral_loaded","support_loss") if not any(r["mode"]==m for r in rows)]))

def run(a):
    if a.stage=="anchors":return pool(a)
    identity=spec(a)
    base=Frozen(identity["parent"],identity["low"],a.device)
    if a.stage=="model":model(a,base)
    elif a.stage=="probe":probe(a,base)
    elif a.stage=="direction":direction(a,base)
