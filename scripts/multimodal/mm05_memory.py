"""Incremental base, recurrent geometry adapter and diagnostic oracle on the same retained high."""
from pathlib import Path
import sys
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from scripts.multimodal.mm03_a_train import save
from scripts.multimodal.mm04_c_targets import SCALES
from scripts.multimodal.mm05_common import *
from scripts.multimodal.mm05_data import data
from scripts.multimodal.mm05_policy import precision
from scripts.multimodal.mm05_cases import evaluate,conditions,rank,score


class Adapter(nn.Module):
    def __init__(self,kind):
        super().__init__();self.kind=kind
        self.frame=nn.Sequential(nn.Linear(157,96),nn.LayerNorm(96),nn.SiLU())
        self.mem=nn.GRU(96,96,batch_first=True) if kind!="base" else None
        self.estimate=nn.Linear(96,2*len(SCALES))
        self.adjust=nn.Sequential(nn.Linear(96+46,96),nn.SiLU(),nn.Linear(96,9))
        nn.init.zeros_(self.adjust[-1].weight);nn.init.zeros_(self.adjust[-1].bias)
        self.register_buffer("scale",torch.tensor(SCALES))

    def forward(self,x,hidden,oracle=None):
        h=self.frame(x)
        if self.mem is not None:h,hidden=self.mem(h,hidden)
        geo,lv=self.estimate(h).chunk(2,-1);lv=lv.clamp(-5,3)
        hints=torch.cat((geo[:,:,:23],lv[:,:,:23]),-1)
        if self.kind=="base":hints=torch.zeros_like(hints)
        if self.kind=="oracle":
            if oracle is None:raise ValueError("Oracle is limited to labeled diagnostic runs")
            hints=torch.cat((oracle[:,:,:23]/self.scale[:23],torch.zeros_like(geo[:,:,:23])),-1)
        return .25*torch.tanh(self.adjust(torch.cat((h,hints),-1))),hidden,geo,lv


def load_adapter(path):
    cp=torch.load(path,map_location="cpu",weights_only=False)
    m=Adapter(cp["kind"]).cuda();m.load_state_dict(cp["model"])
    m.source_sha=digest(path)
    return m.eval().requires_grad_(False)


def fit(seed):
    precision()
    ident=read(ROOT/"A/A0-initial-parent.json")["selected"][str(seed)]
    tables=data(ident,seed,True)
    ts=[{k:torch.as_tensor(r[k],device="cuda") for k in ("causal","base","label","valid","geo","mask")} for r in tables]
    for kind in ("base","memory","oracle"):
        dst=ROOT/f"C/{seed}/{kind}";out=dst/"full.pt";dst.mkdir(parents=True,exist_ok=True)
        torch.manual_seed(seed);rng=np.random.default_rng(seed)
        m=Adapter(kind).cuda();opt=torch.optim.AdamW(m.parameters(),lr=.0003)
        order=rng.permutation(len(ts)).tolist();ptr=0
        slots=[];it=0
        def new():
            nonlocal order,ptr
            if ptr==len(order):order=rng.permutation(len(ts)).tolist();ptr=0
            ix=order[ptr];ptr+=1
            return ix,0,torch.zeros(1,1,96,device="cuda")
        if out.exists():
            p=torch.load(out,map_location="cuda",weights_only=False)
            if p["identity"]!=ident:raise ValueError("C parent changed")
            it=p["updates"];m.load_state_dict(p["model"]);opt.load_state_dict(p["optimizer"])
            slots,ptr,order=p["slots"],p["ptr"],p["order"];rng.bit_generator.state=p["rng"]
        else:slots=[new() for _ in range(16)]
        for update in range(it+1,4001):
            parts=[]
            for ix,pos,h in slots:
                items=[]
                for k in ("causal","base","label","valid","geo","mask"):
                    z=ts[ix][k][pos:pos+32]
                    items.append(F.pad(z,(0,0,0,32-len(z))) if z.ndim==2 else F.pad(z,(0,32-len(z))))
                parts.append(items)
            x,b,y,valid,g,mask=[torch.stack(v) for v in zip(*parts)]
            hidden=torch.cat([z[2] for z in slots],1)
            d,nh,geom,lv=m(x,hidden,g if kind=="oracle" else None)
            err=F.smooth_l1_loss((b+d).clamp(-1,1),y,reduction="none").mean(-1)
            bc=(err*valid).sum()/valid.sum().clamp_min(1)
            e=F.smooth_l1_loss(geom,g/m.scale,reduction="none")
            aux=((e*torch.exp(-lv)+.5*lv)*mask).sum()/mask.sum().clamp_min(1)
            loss=bc+.25*aux
            opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
            slots=[new() if pos+32>=len(ts[ix]["base"]) else (ix,pos+32,nh[:,i:i+1].detach().clone()) for i,(ix,pos,_) in enumerate(slots)]
            if update==1 or update%100==0:
                save(out,dict(schema="MM05-causal-adapter",kind=kind,model=m.state_dict(),optimizer=opt.state_dict(),
                    identity=ident,updates=update,slots=slots,ptr=ptr,order=order,rng=rng.bit_generator.state,source_members=[r["source"] for r in tables]))
                write(dst/"progress.json",dict(updates=update,loss=float(loss.detach()),bc=float(bc.detach()),aux=float(aux.detach())))
        pkg=dst/"package.json";write(pkg,dict(identity=ident,adapter=str(out),diagnostic=kind=="oracle"))
    write(ROOT/f"C/{seed}/ready.json",dict(variants=["base","memory","oracle"],supervised_updates=12000))


def review():
    per={}
    for s in SEEDS:
        st={}
        for k in ("base","memory","oracle"):
            d=ROOT/f"C/{s}/{k}";rs=evaluate(d/"package.json",d/"eval",conditions(DEV),"dev","C-"+k,3,"all")
            # Held-out geometry labels are computed from the actual native public trajectory.
            from scripts.multimodal.mm05_geometry import errors
            st[k]=dict(score=score(rs),geometry=errors(d/"package.json",d/"eval",rs))
        b,m=st["base"],st["memory"]
        improved=(m["geometry"]["relative_error"]<b["geometry"]["relative_error"])
        task=m["score"]["ordered_events"]>b["score"]["ordered_events"] or m["score"]["p95_station_m"]<=.8*b["score"]["p95_station_m"]
        ok=improved and task and m["score"]["ordered_events"]>=b["score"]["ordered_events"] and m["score"]["success"]>=b["score"]["success"]
        if ok:
            dev=ROOT/f"C/{s}/memory"
            again=evaluate(dev/"package.json",dev/"confirm",conditions(DEV)[:4],"reload","C-memory",3)
            first=[read(dev/f"eval/{i:03d}/result.json") for i in range(4)]
            ok=all(x["events"]==y["events"] for x,y in zip(again,first))
        per[s]=dict(results=st,qualified=bool(ok))
    write(ROOT/"C/admission.json",dict(seeds=per,admitted=sum(r["qualified"] for r in per.values())>=2))


if __name__=="__main__":
    if sys.argv[1]=="review":review()
    else:fit(int(sys.argv[1]))
