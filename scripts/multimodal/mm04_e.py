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
    def __init__(self,root):
        self.p=subprocess.Popen([os.getenv("MM04_NATIVE_PYTHON",str(REPO/".venv/bin/python")),"-u","-m","scripts.multimodal.mm04_e_native"],
            cwd=REPO,stdin=subprocess.PIPE,stdout=subprocess.PIPE,env={**os.environ,"MM04_CONTACT_ROOT":str(root)})
    def call(self,name,payload):
        send(self.p.stdin,(name,payload))
        return receive(self.p.stdout)
    def close(self):
        try: send(self.p.stdin,None)
        except BrokenPipeError: pass
        self.p.wait()

class NativeBatch:
    """Distribute independent states across F-reserved native processes; preserve global lane order."""
    def __init__(self,a):
        name=os.getenv("MM04_JOB_NAME")
        requested=int(os.getenv("MM04_E_NATIVE_WORKERS","1"))
        grant=1
        if name:
            lease=read(a.root/"F/leases"/(name+".json"))
            grant=lease["native"]-int(a.stage=="main")
            if grant<1:raise ValueError(f"Missing reserved CF native worker for {name}")
        self.root=a.root
        self.limit=max(1,min(8,requested,grant))
        self.workers=[]
        self.owner={}
        self.pid_set=set()

    def call(self,name,payload):
        if name=="reset":
            count=min(self.limit,len(payload))
            while len(self.workers)<count:
                worker=Native(self.root);self.workers.append(worker);self.pid_set.add(worker.p.pid)
            groups=[[] for _ in range(count)]
            self.owner={}
            for index,path in enumerate(payload):
                proc=index%count
                self.owner[index]=(proc,len(groups[proc]))
                groups[proc].append(path)
            for worker,group in zip(self.workers,groups):send(worker.p.stdin,("reset",group))
            for worker,group in zip(self.workers,groups):
                if receive(worker.p.stdout)!=len(group):raise ValueError("Native reset size mismatch")
            return len(payload)
        if name!="step":raise ValueError(name)
        groups=[{} for _ in self.workers]
        for index,action in payload.items():
            proc,slot=self.owner[index]
            groups[proc][slot]=action
        for worker,group in zip(self.workers,groups):
            if group:send(worker.p.stdin,("step",group))
        results=[receive(w.p.stdout) if group else {} for w,group in zip(self.workers,groups)]
        return {i:results[proc][slot] for i in payload for proc,slot in [self.owner[i]]}

    def close(self):
        for worker in self.workers:worker.close()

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
    native=Native(a.root)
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
                if t and 1<=substeps[t-1]<=10 and not sources[t-1]:
                    features=np.r_[vel[t,:3],wheels[t-1],fingers[t-1],obj[t],int(t==len(raw) and bool(meta.get("failure"))),float((abs(raw[t-1])>=.999).any())]/EXTRA_SCALE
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
    from scripts.multimodal.mm04_update_graph import FixedBackward
    backward=FixedBackward()
    for step in range(begin,nw+nb):
        bridge=step>=nw
        wm.model.requires_grad_(not bridge);wm.bridge.requires_grad_(bridge)
        opt=bridge_opt if bridge else optim
        ids=rng.choice(train,256)
        if bridge or not backward.run("world_model",wm.model.parameters(),
                                      (torch.as_tensor(ids,device=a.device),),loss):
            opt.zero_grad(set_to_none=True)
            objective=loss(ids);objective.backward()
            nn.utils.clip_grad_norm_(wm.parameters(),10.)
        opt.step()
        if (step+1)%200==0 or step+1==nw+nb:
            save(ck,dict(wm=wm.state_dict(),optim=optim.state_dict(),bridge=bridge_opt.state_dict(),step=step+1,rng=rng.bit_generator.state,identity=spec(a)))
            with torch.no_grad(): held=float(loss(val[:1024]))
            emit(out/"actual.json",dict(state="completed" if step+1==nw+nb else "running",wm_updates=min(nw,step+1),
                bridge_updates=max(0,step+1-nw),heldout_loss=held,train_rows=len(train),heldout_rows=len(val),
                extra_recovery_substeps=d["recovery_steps"],checkpoint=str(ck),optimizer_graph=backward.receipt()))
            if step+1<nw+nb and (a.root/"F/yield"/os.environ.get("MM04_JOB_NAME",f"E-model-{a.seed}")).is_file(): raise SystemExit(75)

class Objective:
    def __init__(self,a,base,kind):
        self.a,self.base,self.kind=a,base,kind
        self.wm=Dynamics().to(a.device).eval().requires_grad_(False)
        src=dest(a,"model","shared")
        self.wm.load_state_dict(torch.load(src/"model.pt",map_location=a.device,weights_only=False)["wm"])
        self.anchors=torch.load(src/"data.pt",map_location="cpu",weights_only=False)["anchors"]
        self.train=[x for x in self.anchors if not x["heldout"]]
        self.native=NativeBatch(a) if kind=="CF32-current" else None
        self.substeps=self.queries=0
        base.belief.model.requires_grad_(False)
        # A single-layer GRU without dropout has the same deterministic forward under both
        # modes. cuDNN needs its training reserve space for gradients to causal inputs.
        gru=base.belief.model.memory
        if gru.num_layers!=1 or gru.dropout!=0:raise ValueError("Unregistered observation encoder")
        gru.train()

        base.belief.enc.requires_grad_(False)
        base.low.requires_grad_(False)

    def close(self):
        if self.native:self.native.close()

    def sample(self,idx):
        rng=np.random.default_rng([self.a.seed,self.a.block,idx,930])
        return [self.train[i] for i in rng.integers(len(self.train),size=8)]

    def rollout(self,actor,idx,delta=0.,fixed=None,force_native=False,trace=None):
        from scripts.multimodal.mm04_c import encode_input
        anchors=fixed or self.sample(idx)
        def field(k): return tensor(np.stack([r[k] for r in anchors]),self.a)
        h,v,text,hist,acts,b=map(field,("h","vis","text","hist","acts","base"))
        enc=self.base.belief.enc
        scale=tensor(SCALE,self.a)
        age=field("age")[:,None]
        alive=np.ones(len(anchors),dtype=bool)
        objective=0.;denom=0
        horizon=32 if self.kind=="CF32-current" else 8
        use_native=self.native is not None and (self.kind=="CF32-current" or force_native)
        trace_data={}
        cached=use_native and trace is not None and trace.is_file()
        if cached:
            with trace.open("rb") as f:trace_data=pickle.load(f)
            if trace_data["anchors"]!=[r["path"] for r in anchors]:raise ValueError("Changed CF anchor order")
        elif use_native:
            self.native.call("reset",[x["path"] for x in anchors])
            trace_data=dict(anchors=[r["path"] for r in anchors],steps=[],native_substeps=0)
        lengths=np.asarray([len(r["targets"]) for r in anchors])
        targets_all=tensor(np.stack([[r["targets"][min(t,len(r["targets"])-1)] for r in anchors]
                                     for t in range(horizon)]),self.a)
        for t in range(horizon):
            valid_np=alive & (lengths>t)
            ids=np.flatnonzero(valid_np).tolist()
            if not ids:break
            valid=torch.as_tensor(valid_np.copy(),device=h.device)
            high=actor.compose(h,b,delta if t==0 else 0.)*scale
            low=self.base.low(hist,acts,high[:,:2])
            raw=torch.cat((low,high[:,2:]),1).clamp(-1,1)
            p=(hist[:,-1]-enc.proprio_mean)/enc.proprio_std
            pn,vn,aux,_=self.wm(h,p.clamp(-10,10),v,raw)
            should_expose=age+.02>=.1-1.e-6
            nextv=torch.where(should_expose,vn,v)
            nextp=pn*enc.proprio_std+enc.proprio_mean
            if use_native:
                # One host copy for all actual controls; native lanes still advance in original order.
                request=raw.detach().cpu().numpy()
                selected=request[ids]
                if cached:
                    event=trace_data["steps"][t]
                    if ids!=event["ids"] or not np.array_equal(selected,event["actions"]):
                        raise ValueError("CF replay controls differ before native integration")
                    responses=event["responses"]
                else:
                    responses=self.native.call("step",{i:request[i] for i in ids})
                    spent=sum(r["substeps"] for r in responses.values())
                    self.substeps+=spent
                    if trace is not None:
                        trace_data["steps"].append(dict(ids=ids,actions=selected.copy(),responses=responses))
                        trace_data["native_substeps"]+=spent
                        emit(trace.with_suffix(".paid.json"),dict(native_substeps=trace_data["native_substeps"],ticks=t+1))
                observed_p=nextp.detach().clone(); observed_v=nextv.detach().clone(); observed_aux=aux.detach().clone()
                keys=list(responses)
                if keys!=ids:raise ValueError("Native lane set differs from the live batch")
                index=torch.tensor(keys,device=h.device)
                solved=tensor(np.stack([np.r_[responses[i]["p"],responses[i]["extras"]/EXTRA_SCALE] for i in keys]),self.a)
                observed_p.index_copy_(0,index,solved[:,:52])
                observed_aux.index_copy_(0,index,solved[:,52:])
                fresh=[i for i in keys if responses[i]["image"] is not None]
                if fresh:
                    exposures=[torch.as_tensor(np.stack(rows),device=h.device)
                               for rows in zip(*(responses[i]["image"] for i in fresh),strict=True)]
                    # Keep width one: width eight changes the frozen wrist features on this GPU.
                    for j,i in enumerate(fresh):
                        observed_v[i]=enc.encode_visual(*(x[j:j+1] for x in exposures))[0]
                for i in keys:alive[i]=not responses[i]["done"]
                nextp=nextp+(observed_p-nextp).detach()
                nextv=nextv+(observed_v-nextv).detach()
                aux=aux+(observed_aux-aux).detach()
            targets=targets_all[t]
            cost=F.smooth_l1_loss(aux,targets,reduction="none").mean(1)
            objective=objective+(cost*valid).sum();denom+=len(ids)
            self.queries+=len(anchors)
            age=torch.where(should_expose,0.,age+.02)
            inp=encode_input(enc,nextv,text,nextp,raw,age,torch.ones_like(age))
            high,hseq,_,_,_=self.base.belief.model.sequence(inp[:,None],h.unsqueeze(0))
            h=hseq[:,0];b=high[:,0]/scale;v=nextv
            hist=torch.cat((hist[:,1:],nextp[:,None]),1);acts=torch.cat((acts[:,1:],raw[:,None]),1)
        if use_native and not cached and trace is not None:
            trace.parent.mkdir(parents=True,exist_ok=True)
            tmp=trace.with_suffix(".tmp")
            with tmp.open("wb") as f:pickle.dump(trace_data,f,protocol=5)
            os.replace(tmp,trace)
        return .1*objective/max(denom,1)

_ACTIVE={}
def main_term(a,base,learner,idx):
    if id(a) not in _ACTIVE:
        gate=read(a.root/"E/admission.json")
        if not gate.get("admitted") or gate.get("selected") not in ("H8-current","CF32-current"):raise ValueError("WM not admitted")
        _ACTIVE[id(a)]=Objective(a,base,gate["selected"])
    obj=_ACTIVE[id(a)]
    return obj.rollout(learner.actor,idx)

def verify_parallel_successors(out,objective):
    """One independent paid step from eight recorded solver states checks native lane isolation."""
    if objective is None or objective.native is None or objective.native.limit<2:return 0
    path=out/"parallel-source-check.json"
    if path.exists():
        saved=read(path)
        if not saved["passed"]:raise ValueError(f"Saved native successor mismatch {path}")
        return saved["native_substeps"]
    reserved=out/"parallel-source-reservation.json"
    if reserved.exists():raise RuntimeError(f"Unsettled source check {reserved}")
    distinct={r["path"]:r for r in objective.train}
    picks=list(distinct.values())[:8]
    if len(picks)<2:raise ValueError("Need at least two saved source states for sharding check")
    emit(reserved,dict(max_native_substeps=10*len(picks),anchors=[r["path"] for r in picks],reason="two-lane recovery equivalence"))
    objective.native.call("reset",[r["path"] for r in picks])
    actions={i:np.array(arr(Path(r["episode"]),"action_clipped")[r["tick"]],copy=True) for i,r in enumerate(picks)}
    reply=objective.native.call("step",actions)
    cases=[]
    for i,r in enumerate(picks):
        ep=Path(r["episode"]);t=r["tick"];nextrow=t+1;result=reply[i]
        expect=dict(p=arr(ep,"proprio")[nextrow],o=arr(ep,"object_state")[nextrow],
                    quat=arr(ep,"qpos")[nextrow,3:7].astype(np.float32),substeps=arr(ep,"substeps")[t])
        fields={k:bool(np.array_equal(v,result[k])) for k,v in expect.items()}
        frame=arr(ep,"image_index")
        if frame[t]==frame[nextrow]:fields["image_delivery"]=result["image"] is None
        else:
            fields["image_delivery"]=result["image"] is not None
            if result["image"] is not None:
                for k,image in zip(("rgb","depth","depth_valid"),result["image"],strict=True):
                    fields[k]=bool(np.array_equal(image,arr(ep,k)[frame[nextrow]]))
        cases.append(dict(path=r["path"],tick=t,source=str(ep),equal=fields,native_substeps=result["substeps"]))
    paid=sum(x["native_substeps"] for x in cases)
    passed=all(all(x["equal"].values()) for x in cases)
    emit(path,dict(passed=passed,source_actions="archived actual 23-channel",native_substeps=paid,workers=len(objective.native.workers),cases=cases))
    if not passed:raise ValueError(f"Native source successors differ: {path}")
    return paid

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
    incident_file=out/"backward-incident.json"
    incident=read(incident_file) if incident_file.is_file() else {}
    old_cap=incident.get("native_upper",0)
    measurements=out/"native"
    measurements.mkdir(parents=True,exist_ok=True)
    # Each file is the latest debit from one physical forward. Checkpoint/replay does not consume it again.
    actual_native=sum(read(f)["native_substeps"] for f in measurements.glob("*.paid.json"))
    if objective:objective.substeps=max(actual_native,objective.substeps)
    parity_file=out/"parallel-source-check.json"
    check_reserve=80 if objective is not None and objective.native is not None and objective.native.limit>1 and not parity_file.exists() else 0
    if old_cap+actual_native+check_reserve>512*8*32*10:raise RuntimeError("Source check exceeds CF allowance")
    parity_paid=verify_parallel_successors(out,objective)
    def counters():
        recovered=measurements/"0001.paid.json"
        recover=read(recovered)["native_substeps"] if incident and recovered.is_file() else 0
        return dict(native_substeps_measured=objective.substeps if objective else 0,
            historical_native_substeps_lower=incident.get("native_lower",0),historical_native_substeps_upper=old_cap,
            extra_recovery_substeps=recover+parity_paid,parallel_source_check_substeps=parity_paid,
            recovery_forward_included_in_measured=True,parallel_check_is_separate=True,model_updates=learner.counts["model_joint"],
            native_cf_workers=len(objective.native.workers) if objective and objective.native else 0,
            peak_cf_worker_processes=len(objective.native.pid_set) if objective and objective.native else 0,
            evaluation_native_workers=1,worker_phases="CF pool closed before sequential single-lane evaluation",
            historical_model_query_bounds=incident.get("model_query_bounds",[0,0]),recovery_incident=str(incident_file) if incident else None)
    try:
        for step in range(step0,512):
            ids=np.random.default_rng([a.seed,step,710]).choice(valid,256)
            reservation=out/f"updates/{step+1:04d}.json"
            trace=(measurements/f"{step+1:04d}.pkl") if a.variant=="CF32-current" else None
            replay=trace is not None and trace.is_file()
            if trace is not None and trace.with_suffix(".paid.json").exists() and not replay:
                raise RuntimeError(f"Partial CF trajectory already debited; reconcile before further integration: {trace}")
            max_native=10*sum(min(32,len(r["targets"])) for r in objective.sample(step)) if trace is not None else 0
            if trace is not None and not replay and old_cap+parity_paid+objective.substeps+max_native>512*8*32*10:
                emit(out/"actual.json",dict(state="completed",scientific_status="NA_insufficient_remaining_native_budget",
                    bc_updates=step,development=None,model_queries=objective.queries,**counters()))
                return
            if reservation.is_file():
                if step==0 and incident and not (out/"applied.jsonl").exists():
                    pass  # The traced exception precedes optimizer.step; keep the original intention.
                elif not replay:raise RuntimeError(f"Existing optimization intent needs reconciliation: {reservation}")
                elif (out/"applied.jsonl").is_file() and any(json.loads(line)["step"]==step+1
                        for line in (out/"applied.jsonl").read_text().splitlines()):
                    raise RuntimeError("Applied update present without its checkpoint")
            else:emit(reservation,dict(step=step+1,bc=1,cf_substeps_reserved=max_native))
            if step==0 and incident:
                emit(out/"recovery-reservation.json",dict(step=1,bc=1,native_substeps_reserved=max_native,
                    previously_charged_native_upper=old_cap,eligible=old_cap+max_native<=512*8*32*10))
            aux=objective.rollout(learner.actor,step,trace=trace) if objective else None
            metrics=learner.bc_step(*(tensor(bc[k][ids],a).clamp(-1,1) if k=="label" else tensor(bc[k][ids],a) for k in ("state","base","label")),aux)
            if metrics:
                with (out/"applied.jsonl").open("a") as f:f.write(json.dumps(dict(step=step+1,**metrics))+"\n")
            save(ck,dict(schema="MM04-E-residual-v1",identity=identity,learning=learner.pack(),step=step+1,
                     native_substeps=objective.substeps if objective else 0,model_queries=objective.queries if objective else 0,**counters()))
            if (step+1)%16==0:
                emit(out/"actual.json",dict(state="running",bc_updates=step+1,cf_native_substeps=objective.substeps if objective else 0,
                                           model_queries=objective.queries if objective else 0,**counters()))
                jobname=os.getenv("MM04_JOB_NAME")
                if jobname and step+1<512 and (a.root/"F/yield"/jobname).is_file():raise SystemExit(75)
    finally:
        if objective:objective.close()
    lane=Lane(a,base,learner,np.random.default_rng(a.seed))
    try: cases=evalset(a,lane,out,ck,DEV)
    finally:lane.close()
    emit(out/"actual.json",dict(state="completed",bc_updates=512,cf_native_substeps=objective.substeps if objective else 0,
        model_queries=objective.queries if objective else 0,development=str(out/"development.json"),checkpoint=str(ck),
        max_ordered_events=max(len(x["events"]) for x in cases),scientific_status="full_registered_probe",**counters()))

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
    if objective.native is None: objective.native=NativeBatch(a)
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
