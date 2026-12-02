"""Fixed 16-row inference for collection, selection, export and native evaluation."""
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch import nn

from learning.multimodal.mm03_low import LowPolicy
from learning.multimodal.mm03_task import load_task_actor
from scripts.multimodal.mm04_b import HomeLow
from scripts.multimodal.mm04_c import OnlineBelief,encode_input
from scripts.multimodal.mm05_common import SCALE,PROTOCOL,digest


def precision():
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True


class LowResidual(nn.Module):
    def __init__(self,parent):
        super().__init__()
        self.parent=parent.requires_grad_(False).eval()
        self.actor=nn.Sequential(nn.Linear(152,96),nn.Tanh(),nn.Linear(96,64),nn.Tanh(),nn.Linear(64,16))
        self.value=nn.Sequential(nn.Linear(152,96),nn.Tanh(),nn.Linear(96,64),nn.Tanh(),nn.Linear(64,1))
        nn.init.zeros_(self.actor[-1].weight); nn.init.zeros_(self.actor[-1].bias)
        self.log_std=nn.Parameter(torch.full((16,),-2.8))
        self.register_buffer("bound",torch.full((16,),.01))
        self.register_buffer("units",torch.tensor([.07,.08]))

    def base(self,x,cmd):
        if isinstance(self.parent,LowPolicy):return self.parent.from_features(x,cmd)[0]
        return self.parent.actual(self.parent.outputs(x,cmd)[0])

    def parts(self,x,cmd):
        home=isinstance(self.parent,HomeLow)
        mean=self.parent.mean if home else self.parent.feature_mean
        std=self.parent.std if home else self.parent.feature_std
        inputs=torch.cat((((x-mean)/std).clamp(-8,8),cmd/self.units),-1)
        return self.base(x,cmd),self.actor(inputs),self.value(inputs)[:,0]

    def forward(self,h,p,cmd):
        base,mu,_=self.parts(LowPolicy.features(h,p),cmd)
        return (base+self.bound*mu.tanh()).clamp(-1,1)


def load_low(path,device):
    p=torch.load(path,map_location="cpu",weights_only=False)
    if p.get("schema")=="MM05-L16":
        if digest(p["parent"])!=p["parent_sha"]:raise ValueError("Changed low parent")
        model=LowResidual(load_low(p["parent"],device)).to(device)
        model.load_state_dict(p["model"])
    elif p.get("schema")=="MM04-home-L16-v1":model=HomeLow.load(path,device)
    else:model=LowPolicy.load(path,device)
    return model.to(device).eval()


class Group:
    def __init__(self,identity,actor=None,adapter=None,device="cuda"):
        precision()
        self.id,self.device,self.actor,self.adapter=identity,torch.device(device),actor,adapter
        if digest(identity["high"])!=identity["high_sha"] or digest(identity["low"])!=identity["actuation_low_sha"]:
            raise ValueError("Changed frozen parent")
        self.belief=None
        if identity["high_kind"]=="H9":
            self.enc,self.vocab,_=load_task_actor(identity["high"],device); self.dim=260
        else:
            self.belief=OnlineBelief.load(identity["high"],device)
            self.enc,self.vocab=self.belief.enc,self.belief.vocab; self.dim=96
        self.enc.requires_grad_(False).eval()
        self.low=load_low(identity["low"],device).requires_grad_(False)
        self.scale=torch.tensor(SCALE,device=device)
        self.hist=np.zeros((16,10,52),np.float32);self.prev=np.zeros((16,10,23),np.float32)
        self.fresh=np.ones(16,bool)
        self.visual=torch.zeros(16,48,device=device)
        self.text=torch.zeros(16,32,device=device)
        self.hidden=torch.zeros(1,16,96,device=device)
        self.aug_hidden=torch.zeros(1,16,96,device=device)
        self.timing=np.zeros((16,3),np.float32)
        self.raw_context=None
        self.fixed=None
        self.observer=None
        self.observer_hidden=torch.zeros_like(self.aug_hidden)
        self.observer_valid=np.zeros(16,bool)

    def enable_fixed_collection(self):
        from scripts.multimodal.mm05_common import ROOT,REPO,read
        from scripts.multimodal.mm05_task_graph import FixedTask
        receipt=ROOT/"F/performance/mm05-fixed-task.json"
        if self.belief or (self.adapter and self.adapter.kind=="oracle") or not receipt.is_file():return
        r=read(receipt)
        if r["source"]==digest(REPO/"scripts/multimodal/mm05_task_graph.py") and all(x["exact"] for x in r["cases"]):
            self.fixed=FixedTask(self)

    def collect_features(self,obs):
        return self.fixed.observe(obs) if self.fixed is not None else self.observe(obs)

    @torch.no_grad()
    def reset(self,slot_text):
        if not slot_text:return
        keys=list(slot_text)
        tokens=np.zeros((16,len(self.vocab.encode(next(iter(slot_text.values()))))),dtype=np.int64)
        for k,p in slot_text.items():tokens[k]=self.vocab.encode(p)
        word=self.enc.encode_text(torch.tensor(tokens,device=self.device))
        self.text[keys]=word[keys]
        self.hidden[:,keys]=0;self.aug_hidden[:,keys]=0;self.visual[keys]=0;self.fresh[keys]=True
        self.observer_hidden[:,keys]=0;self.observer_valid[keys]=True
        self.timing[keys]=0

    @torch.no_grad()
    def observe(self,obs,noise=None):
        keys=list(obs)
        if not keys:return {}
        cameras=[k for k in keys if obs[k]["image"] is not None]
        if cameras:
            inp=[]
            for i in range(3):
                ex=obs[cameras[0]]["image"][i]
                batch=np.zeros((16,*ex.shape),ex.dtype)
                for k in cameras:batch[k]=obs[k]["image"][i]
                inp.append(torch.as_tensor(batch,device=self.device))
            image=self.enc.encode_visual(*inp)
            self.visual[cameras]=image[cameras]
        for k,o in obs.items():
            if o["image_t"]>o["time"]+1e-7:raise ValueError("Future exposure")
            if self.fresh[k]:
                self.hist[k]=o["p"];self.prev[k]=o["prev"];self.fresh[k]=False
            else:
                self.hist[k,:-1]=self.hist[k,1:];self.prev[k,:-1]=self.prev[k,1:]
                self.hist[k,-1]=o["p"];self.prev[k,-1]=o["prev"]
            self.timing[k]=(o["time"]-o["image_t"],1.,o["time"])
        h,p,t=[torch.as_tensor(v,device=self.device) for v in (self.hist,self.prev,self.timing)]
        low=LowPolicy.features(h,p)
        causal=encode_input(self.enc,self.visual,self.text,h[:,-1],p[:,-1],t[:,:1],t[:,1:2])
        if self.belief:
            high,feat,_,_,hidden=self.belief.model.sequence(causal[:,None],self.hidden)
            self.hidden[:,keys]=hidden[:,keys];s=feat[:,0];base=high[:,0]/self.scale
        else:
            high,_=self.enc.high_features(self.visual,self.text,h,p,t)
            base=high/self.scale
            seq=torch.cat((((h-self.enc.proprio_mean)/self.enc.proprio_std).clamp(-10,10),
                           ((p-self.enc.action_mean)/self.enc.action_std).clamp(-10,10)),-1)
            s=torch.cat((self.visual,self.text,self.enc.history_model(seq.flatten(1)),seq[:,-1],base),-1)
        if self.adapter:
            oracle=None
            if self.adapter.kind=="oracle":
                oracle=torch.zeros(16,23,device=self.device)
                for k in keys:oracle[k]=torch.as_tensor(obs[k]["oracle"],device=self.device)
            delta,hidden,self.last_geom,_=self.adapter(causal[:,None],self.aug_hidden,oracle[:,None] if oracle is not None else None)
            self.aug_hidden[:,keys]=hidden[:,keys];base=base+delta[:,0]
        n=torch.zeros_like(base)
        if noise:
            for k,v in noise.items():n[k]=torch.as_tensor(v,device=self.device)
        correction=(self.actor(s) if self.actor else torch.zeros_like(base))
        raw=base+(correction+n).clamp(-.25,.25)
        applied=raw.clamp(-1,1)
        high_applied=applied*self.scale
        physical=torch.cat((self.low(h,p,high_applied[:,:2]),high_applied[:,2:]),1).clamp(-1,1)
        parts=(s,base,raw*self.scale,applied,physical,low,causal)
        keys_out=("state","base","high_request_raw","act","action","low_features150","causal")
        widths=(self.dim,9,9,9,23,150,157)
        if self.observer is not None:
            delta,hidden,_,_=self.observer(causal[:,None],self.observer_hidden)
            self.observer_hidden[:,keys]=hidden[:,keys]
            parts+=(base+delta[:,0],);keys_out+=("observed_base",);widths+=(9,)
        packed=torch.cat(parts,1).cpu().numpy()
        return {k:dict(zip(keys_out,np.split(packed[k],np.cumsum(widths)[:-1]),strict=True)) for k in keys}

    def capture(self):
        fields=("hist","prev","fresh","visual","text","hidden","aug_hidden","timing")
        if self.observer is not None:fields+=("observer_hidden","observer_valid")
        return {k:(v.detach().cpu() if torch.is_tensor(v) else v.copy()) for k in fields for v in [getattr(self,k)]}

    def restore(self,pack):
        if self.observer is not None and "observer_hidden" not in pack:self.observer_valid[:]=False
        for k,v in pack.items():
            target=getattr(self,k)
            if torch.is_tensor(target):target.copy_(v)
            else:target[:]=v
