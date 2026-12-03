"""Differentiable H8 using the frozen H06 GRU, learned low, camera and reference mapping."""
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scripts.multimodal.mm03_a_train import save
from scripts.multimodal.mm05_common import digest,read,write
from scripts.multimodal.mm06_contact import COUNTS
from scripts.multimodal.mm06_eval import ROOT
from scripts.multimodal.mm06_policy import backbone_input,project,SCALES

KEYS=("hist","prev","visual","text","state","age")
HORIZONS=(1,2,4,8)

def dataset(sealed):
    chunks=[];train=[];valid=[];modes=[];ends=[];at=0
    for rec in sealed["episodes"]:
        r=read(rec)
        if not r["rows"]:continue
        if digest(r["rows"])!=r["sha256"]:raise ValueError("Sealed probe shard changed")
        with np.load(r["rows"]) as file:
            table={k:file[k] for k in file}
        n=len(table["reward"])
        (valid if r["case"]["scene"]=="tr_offset" else train).extend(range(at,at+n))
        ends.extend([at+n]*n)
        chunks.append(table);at+=n
    if not chunks:raise ValueError("No paid current-parent probe data")
    data={k:torch.as_tensor(np.concatenate([x[k] for x in chunks]),device="cuda",dtype=torch.float) for k in chunks[0]}
    data["end"]=torch.tensor(ends,device="cuda")
    return data,torch.tensor(train,device="cuda",dtype=torch.long),torch.tensor(valid,device="cuda",dtype=torch.long)


class ContactModel(nn.Module):
    def __init__(self,group,label_dim,scales):
        super().__init__()
        self.enc=group.enc;self.mem=group.memory;self.low=group.low
        self.register_buffer("units",torch.as_tensor(SCALES,device="cuda"))
        for k,v in group.limits.items():
            if k in ("offset","scale","speed","acc","track","base"):
                self.register_buffer("limit_"+k,torch.as_tensor(v,dtype=torch.float))
        self.register_buffer("scales",scales)
        self.body=nn.Sequential(nn.Linear(114+52+48+9,256),nn.LayerNorm(256),nn.SiLU(),
                       nn.Linear(256,192),nn.SiLU(),nn.Linear(192,52+label_dim+3))
        self.visual_bridge=nn.Sequential(nn.Linear(114+52+48+9,128),nn.SiLU(),nn.Linear(128,48))
        self.label_dim=label_dim

    def interval(self,pr,ref,old,dt):
        q=(pr[:,16:22]-self.limit_offset)/self.limit_scale
        ref=ref[:,16:22];v=(ref-old[:,16:22])/dt
        lo=torch.stack((-torch.ones_like(q),q-self.limit_track,ref-self.limit_speed*dt,ref+v*dt-self.limit_acc*dt.square())).amax(0)
        hi=torch.stack((torch.ones_like(q),q+self.limit_track,ref+self.limit_speed*dt,ref+v*dt+self.limit_acc*dt.square())).amin(0)
        fallback=torch.maximum((q-self.limit_track).clamp(-1,1),torch.minimum(ref,(q+self.limit_track).clamp(-1,1)))
        bad=lo>hi
        base=self.limit_base.expand(len(q),2);jaw=torch.ones_like(q[:,:1])
        return torch.cat((-base,torch.where(bad,fallback,lo),-jaw,base,torch.where(bad,fallback,hi),jaw),-1)

    def step(self,c,applied):
        h,p,v,z,st,age=[c[k] for k in KEYS]
        x=torch.cat((st,((h[:,-1]-self.enc.proprio_mean)/self.enc.proprio_std).clamp(-10,10),v,applied),-1)
        dp,l,r,cont,span=self.body(x).split([52,self.label_dim,1,1,1],dim=1)
        next_p=h[:,-1]+dp*self.enc.proprio_std
        # A surviving decision spans a full control period. The duration head handles the short terminal interval.
        prob=cont.sigmoid()
        d_terminal=.002+.018*span.sigmoid()
        dt=.02*prob+(1.-prob)*d_terminal
        # Conditional continuation advances the camera by one full control even if the episode has small termination probability.
        elapsed=age[:,None]+.02
        exposure=elapsed>=.1-1.e-6
        nv=torch.where(exposure,v+self.visual_bridge(x),v)
        newage=torch.where(exposure,elapsed-.1,elapsed).clamp(0.,.1)
        hi=applied*self.units
        command=torch.cat((self.low(h,p,hi[:,:2]),hi[:,2:]),1).clamp(-1,1)
        nh=torch.cat((h[:,1:],next_p[:,None]),1)
        npast=torch.cat((p[:,1:],command[:,None]),1)
        interval=self.interval(next_p,command,p[:,-1],torch.full_like(dt,.02))
        sensor=torch.cat((newage/.1,torch.ones_like(dt),torch.ones_like(dt)),1)
        inp=backbone_input(self.enc,nv,z,nh,npast,sensor,interval)
        # cuDNN inference-mode RNNs do not retain activations for action gradients.
        # The native PyTorch GRU uses the identical frozen weights without a dropout-mode change.
        with torch.backends.cudnn.flags(enabled=False):
            nhid,_=self.mem(inp[:,None],st[:,:96].unsqueeze(0).contiguous())
        c2=dict(hist=nh,prev=npast,visual=nv,text=z,state=torch.cat((nhid[:,0],interval),1),age=newage[:,0])
        return c2,l,r[:,0],cont[:,0],dt[:,0]

    def returns(self,c,actor,delta=None):
        ret=torch.zeros(len(c["age"]),device="cuda");weight=torch.ones_like(ret)
        for t in range(8):
            req=actor(c["state"])
            if t==0 and delta is not None:req=(req+delta).clamp(-1,1)
            c,l,r,cont,dt=self.step(c,project(c["state"],req))
            ret=ret+weight*r;weight=weight*cont.sigmoid()*torch.exp(-dt/40.)
        return ret


def simulate(model,data,ids,metrics=False):
    c={k:data[k][ids] for k in KEYS}
    loss=0.;visual_loss=0.;values={}
    for t in range(8):
        nxt=ids+t
        mask=nxt<data["end"][ids]
        nxt=torch.minimum(nxt,data["end"][ids]-1)
        c,l,r,logit,dt=model.step(c,data["applied"][nxt])
        if t+1 not in HORIZONS:continue
        prop=(c["hist"][:,-1]-data["next_p"][nxt])/model.enc.proprio_std
        vis=c["visual"]-data["next_visual"][nxt]
        lab=l-data["labels"][nxt]/model.scales
        rerr=r-data["reward"][nxt]
        e=F.smooth_l1_loss(prop,torch.zeros_like(prop),reduction="none").mean(-1)
        e+=F.smooth_l1_loss(lab,torch.zeros_like(lab),reduction="none").mean(-1)
        e+=F.smooth_l1_loss(rerr,torch.zeros_like(rerr),reduction="none")
        e+=F.binary_cross_entropy_with_logits(logit,data["cont"][nxt],reduction="none")
        e+=((dt-data["actual_dt"][nxt])/.02).square()
        v=F.smooth_l1_loss(vis,torch.zeros_like(vis),reduction="none").mean(-1)
        loss+=((e+v)*mask).sum()/mask.sum().clamp_min(1)
        visual_loss+=(v*mask).sum()/mask.sum().clamp_min(1)
        if metrics:
            values[t+1]=dict(mask=mask,physical=lab.abs()*model.scales,reward_abs=rerr.abs(),
                  continue_brier=(logit.sigmoid()-data["cont"][nxt]).square(),dt_error_ms=1000*(dt-data["actual_dt"][nxt]).abs(),
                  failure_probability=1-logit.sigmoid(),actual_failure=1-data["cont"][nxt],
                  net_load_prediction=l[:,-8]*model.scales[-8],net_load_target=data["labels"][nxt,-8])
    return loss/4,visual_loss/4,values


def fit(seed,group,sealed):
    folder=ROOT/f"E/{seed}"
    data,train,valid=dataset(sealed)
    torch.manual_seed(seed+176)
    scales=data["labels"][train].abs().quantile(.9,dim=0).clamp_min(.005)
    model=ContactModel(group,len(scales),scales).cuda();opt=torch.optim.AdamW(model.body.parameters(),lr=.0003)
    bridge=torch.optim.AdamW(model.visual_bridge.parameters(),lr=.0002)
    g=torch.Generator(device="cuda").manual_seed(seed+52)
    ck=folder/"fit-state.pt";n=0;end=9000
    if ck.exists():
        cp=torch.load(ck,map_location="cpu",weights_only=False)
        if cp["parent"]!=sealed["parent_sha256"]:raise ValueError("Fit parent changed")
        model.body.load_state_dict(cp["body"]);model.visual_bridge.load_state_dict(cp["bridge"])
        opt.load_state_dict(cp["opt"]);bridge.load_state_dict(cp["bopt"]);g.set_state(cp["rng"]);n=cp["n"]
    # The intent is charged before the optimizer group is submitted. An interrupted group stays unknown/paid.
    intent=folder/"fit-intent.json"
    if intent.exists() and read(intent)["end"]>n:raise RuntimeError("A paid WM optimizer group is not retained")
    for a in range(n,end,32):
        z=min(end,a+32);write(intent,dict(start=a,end=z,parent=sealed["parent_sha256"]))
        for i in range(a,z):
            ids=train[torch.randint(len(train),(128,),device="cuda",generator=g)]
            loss,vis,_=simulate(model,data,ids)
            chosen=opt if i<8000 else bridge
            model.zero_grad(set_to_none=True);(loss if i<8000 else vis).backward()
            torch.nn.utils.clip_grad_norm_(model.body.parameters() if i<8000 else model.visual_bridge.parameters(),5.)
            chosen.step()
        save(ck,dict(body=model.body.state_dict(),bridge=model.visual_bridge.state_dict(),scales=model.scales,
               opt=opt.state_dict(),bopt=bridge.state_dict(),rng=g.get_state(),n=z,parent=sealed["parent_sha256"]))
    with torch.no_grad():
        logs={}
        for im,m in enumerate(COUNTS):
            subset=valid[data["mode"][valid,im].bool()]
            stats={}
            for ids in subset.split(128):
                if not len(ids):continue
                vals=simulate(model,data,ids,True)[2]
                for h,v in vals.items():
                    mask=v.pop("mask")
                    if not mask.any():continue
                    for k,x in v.items():stats.setdefault((h,k),[]).append(x[mask].cpu())
            logs[m]=dict(rows=len(subset),horizons={str(h):{k:dict(mean=x.mean(0).tolist(),p95=x.quantile(.95,dim=0).tolist())
                for (hh,k),pieces in stats.items() if hh==h for x in [torch.cat(pieces)]} or None for h in HORIZONS})
    calibration={}
    with torch.no_grad():
        for im,m in enumerate(COUNTS):
            ids=valid[data["mode"][valid,im].bool()]
            probs=[];events=[];lead_ms=[]
            for chunk in ids.split(128):
                if not len(chunk):continue
                predictions=simulate(model,data,chunk,True)[2]
                first=predictions[1];probs.extend(first["failure_probability"].cpu().tolist())
                events.extend(first["actual_failure"].cpu().tolist())
                for horizon,forecast in predictions.items():
                    hit=forecast["mask"] & (forecast["actual_failure"]>.5) & (forecast["failure_probability"]>=.5)
                    for t in chunk[hit]:
                        lead_ms.append(float(1000*data["actual_dt"][t:t+horizon].sum()))
            probs=np.asarray(probs);events=np.asarray(events)
            bins=[]
            for lo,hi in [(0,.25),(.25,.5),(.5,.75),(.75,1.00001)]:
                hit=(probs>=lo)&(probs<hi)
                bins.append(dict(range=[lo,min(1.,hi)],samples=int(hit.sum()),
                            predicted=float(probs[hit].mean()) if hit.any() else None,
                            observed=float(events[hit].mean()) if hit.any() else None))
            calibration[m]=dict(one_step_terminal_risk=bins,correct_terminal_forecasts=len(lead_ms),
                lead_time_ms_median=float(np.median(lead_ms)) if lead_ms else None)
    write(folder/"fit.json",dict(parent_sha256=sealed["parent_sha256"],coverage=sealed["coverage"],updates=8000,
         bridge_updates=1000,train_rows=len(train),heldout_rows=len(valid),holdout_scene="tr_offset",
         validation=logs,targets="object_state, net force N, TCP m, bilateral fraction, 4 wheel support fractions, peak slip m/s",
         risk_calibration_and_heldout_terminal_lead=calibration,dataset=digest(folder/"collection/sealed.json")))
    return model.requires_grad_(False).eval(),data,train
