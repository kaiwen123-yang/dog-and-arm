"""H06 causal representation, execution intervals and padded16 deployment."""
from pathlib import Path
import hashlib
import fcntl
import os
import numpy as np
import torch
from torch import nn
from learning.multimodal.mm03_low import LowPolicy
from learning.multimodal.mm03_task import load_task_actor
from scripts.multimodal.mm05_common import digest, read, SCALE
from scripts.multimodal.mm05_policy import load_low, precision

ROOT=Path("/root/autodl-tmp/mm06-20261203")
LEGACY=Path("/root/autodl-tmp/mm05-20261202")
ABI="H06-spatial4x4-causal-gru96-feasible-v1"
INPUT_DIM=48+32+96+75+3+18
STATE_DIM=96+18
SCALES=np.array(SCALE,dtype=np.float32)
def initial(seed):
    from scripts.multimodal.mm05_common import REPO
    return read(REPO/"results/multimodal/mm05_20261202/A1.json")["selected"][str(seed)]

def bounds(pr,prev,older,fresh,dt,limits):
    """Normalized arm target intersection. On an empty set preserve hard range and tracking."""
    scale=np.asarray(limits["scale"])
    offset=np.asarray(limits["offset"])
    q=(pr[...,16:22]-offset)/scale
    ref=np.where(fresh[...,None],q,prev[...,16:22])
    refvel=np.where(fresh[...,None],0.,(ref-older[...,16:22])/dt[...,None])
    d=dt[...,None]
    speed=np.array(limits["speed"])
    acc=np.array(limits["acc"])
    track=np.array(limits["track"])
    floor=np.stack((np.full_like(q,-1.),q-track,ref-speed*d,ref+refvel*d-acc*d*d))
    ceil=np.stack((np.full_like(q,1.),q+track,ref+speed*d,ref+refvel*d+acc*d*d))
    lo=floor.max(0);hi=ceil.min(0)
    conflict=lo>hi
    # Closest non-increasing tracking error, retaining speed/accel if attainable.
    tracklo=np.clip(q-track,-1.,1.);trackhi=np.clip(q+track,-1.,1.)
    closest=np.clip(ref,np.minimum(q,ref),np.maximum(q,ref))
    fallback=np.clip(closest,tracklo,trackhi)
    lo=np.where(conflict,fallback,lo);hi=np.where(conflict,fallback,hi)
    shape=(*q.shape[:-1],2)
    base=np.broadcast_to(limits["base"],shape)
    jaw=np.ones((*q.shape[:-1],1))
    interval=np.concatenate((-base,lo,-jaw,base,hi,jaw),-1)
    violation=np.maximum(floor-fallback,0.)+np.maximum(fallback-ceil,0.)
    return interval.astype("f"),conflict, np.where(conflict[None,...],violation,0.).astype("f")

def project(state,proposal):
    lo,hi=state[...,-18:-9],state[...,-9:]
    return .5*((hi+lo)+(hi-lo)*proposal.clamp(-1.,1.))

def teacher_project(state,label):
    return torch.maximum(state[...,-18:-9],torch.minimum(state[...,-9:],label))

class Memory06(nn.Module):
    def __init__(self):
        super().__init__()
        self.inp=nn.Sequential(nn.Linear(INPUT_DIM,128),nn.LayerNorm(128),nn.SiLU())
        self.gru=nn.GRU(128,96,batch_first=True)
        self.geometry=nn.Linear(96,30)
    def forward(self,x,hidden=None):
        return self.gru(self.inp(x),hidden)

class Head06(nn.Module):
    def __init__(self,*_):
        super().__init__()
        self.layers=nn.Sequential(nn.Linear(STATE_DIM,192),nn.LayerNorm(192),nn.SiLU(),nn.Linear(192,128),nn.SiLU(),nn.Linear(128,9),nn.Tanh())
    def forward(self,x):
        return self.layers(x)

def backbone_input(enc,vision,lang,h,p,sensor,interval):
    seq=torch.cat((((h-enc.proprio_mean)/enc.proprio_std).clamp(-10,10),
                   ((p-enc.action_mean)/enc.action_std).clamp(-10,10)),-1)
    return torch.cat((vision,lang,enc.history_model(seq.flatten(1)),seq[:,-1],sensor,interval),-1)

def locked_backbone(identity,device):
    if digest(identity["high"])!=identity["high_sha"] or digest(identity["low"])!=identity["actuation_low_sha"]:
        raise ValueError("Changed H06 source")
    enc,vocab,_=load_task_actor(identity["high"],device)
    return enc.eval().requires_grad_(False),vocab

class Group06:
    def __init__(self,package,actor=None,device="cuda"):
        precision()
        p=torch.load(package,map_location="cpu",weights_only=False) if not isinstance(package,dict) else package
        if p["abi"]!=ABI:raise ValueError("H06 ABI differs")
        self.device=torch.device(device);self.id=p["identity"];self.dim=STATE_DIM
        self.limits=p["limits"]
        self.enc,self.vocab=locked_backbone(self.id,device)
        self.low=load_low(self.id["low"],device).requires_grad_(False).eval()
        fingerprint=hashlib.sha256()
        for key,val in sorted(p["memory"].items()):
            fingerprint.update(key.encode());fingerprint.update(val.detach().cpu().contiguous().numpy().tobytes())
        self.representation_sha=fingerprint.hexdigest()
        self.memory=Memory06().to(device);self.memory.load_state_dict(p["memory"]);self.memory.requires_grad_(False).eval()
        self.actor=actor if actor is not None else Head06().to(device)
        if actor is None:self.actor.load_state_dict(p["head"])
        self.actor.eval()
        self.hist=np.zeros((16,10,52),"f");self.prev=np.zeros((16,10,23),"f")
        self.fresh=np.ones(16,bool);self.last_t=np.zeros(16)
        self.text=torch.zeros(16,32,device=device);self.visual=torch.zeros(16,48,device=device)
        self.hidden=torch.zeros(1,16,96,device=device)
        self.previous_dt=np.full(16,.02)
    @torch.no_grad()
    def reset(self,slot_text):
        if not slot_text:return
        keys=list(slot_text);words=np.zeros((16,24),np.int64)
        for k,t in slot_text.items():words[k]=self.vocab.encode(t)
        out=self.enc.encode_text(torch.as_tensor(words,device=self.device))
        self.text[keys]=out[keys];self.visual[keys]=0.;self.hidden[:,keys]=0.
        self.fresh[keys]=True;self.last_t[keys]=0.;self.previous_dt[keys]=.02
    @torch.no_grad()
    def observe(self,obs,noise=None):
        keys=list(obs)
        if not keys:return {}
        cams=[k for k in keys if obs[k]["image"] is not None]
        if cams:
            inp=[]
            for i in range(3):
                v=obs[cams[0]]["image"][i]
                a=np.zeros((16,*v.shape),v.dtype)
                for k in cams:a[k]=obs[k]["image"][i]
                inp.append(torch.as_tensor(a,device=self.device))
            self.visual[cams]=self.enc.encode_visual(*inp)[cams]
        first=self.fresh.copy();sensor=np.zeros((16,3),"f");dt=np.full(16,.02)
        for k in keys:
            o=obs[k];t=o["time"];age=t-o["image_t"]
            if age< -1e-7:raise ValueError("Future H06 exposure")
            dt[k]=.02 if first[k] else t-self.last_t[k]
            if not 0<dt[k]<.02001:raise ValueError(("unexpected observation gap",k,t,self.last_t[k]))
            if first[k]:
                self.hist[k]=o["p"];self.prev[k]=o["prev"]
            else:
                self.hist[k,:-1]=self.hist[k,1:];self.prev[k,:-1]=self.prev[k,1:]
                self.hist[k,-1]=o["p"];self.prev[k,-1]=o["prev"]
            self.fresh[k]=False;self.last_t[k]=t
            sensor[k]=[age/.1,1.,dt[k]/.02]
        e,conflict,relax=bounds(self.hist[:,-1],self.prev[:,-1],self.prev[:,-2],first,dt,self.limits)
        tensors=[torch.as_tensor(v,device=self.device) for v in (self.hist,self.prev,sensor,e)]
        h,p,sens,interval=tensors
        x=backbone_input(self.enc,self.visual,self.text,h,p,sens,interval)
        y,nh=self.memory(x[:,None],self.hidden)
        self.hidden[:,keys]=nh[:,keys]
        state=torch.cat((y[:,0],interval),-1)
        proposal=self.actor(state)
        if noise:
            for k,z in noise.items():proposal[k]+=torch.as_tensor(z,device=self.device)
        proposal=proposal.clamp(-1,1)
        action=project(state,proposal)
        high=action*torch.as_tensor(SCALES,device=self.device)
        physical=torch.cat((self.low(h,p,high[:,:2]),high[:,2:]),-1).clamp(-1,1)
        geometry=self.memory.geometry(y[:,0])
        pack=torch.cat((state,proposal,action,physical,LowPolicy.features(h,p),geometry,x),-1).cpu().numpy()
        parts=np.cumsum([STATE_DIM,9,9,23,150,30,INPUT_DIM])[:-1]
        out={}
        for k in keys:
            st,req,act,physical,low,geo,causal=np.split(pack[k],parts)
            out[k]=dict(state=st,executor=st[-18:],base=np.zeros(9,"f"),proposal=req,high_request_raw=req*SCALES,
                        applied_high_si=act*SCALES,act=act,action=physical,low_features150=low,geometry=geo,
                        causal=causal,conflict=conflict[k],constraint_relaxation=relax[:,k])
        return out
    collect_features=observe
    @torch.no_grad()
    def action_for(self,features,proposals):
        keys=list(features);z=np.zeros((16,9),"f");s=np.zeros((16,STATE_DIM),"f")
        for k in keys:z[k]=proposals[k];s[k]=features[k]["state"]
        z=torch.as_tensor(z,device=self.device).clamp(-1,1)
        a=project(torch.as_tensor(s,device=self.device),z);hi=a*torch.as_tensor(SCALES,device=self.device)
        phys=torch.cat((self.low(torch.as_tensor(self.hist,device=self.device),torch.as_tensor(self.prev,device=self.device),hi[:,:2]),hi[:,2:]),-1).clamp(-1,1)
        values=torch.cat((z,a,phys),-1).cpu().numpy()
        return {k:features[k]|dict(proposal=values[k,:9],high_request_raw=values[k,:9]*SCALES,act=values[k,9:18],
                                   applied_high_si=values[k,9:18]*SCALES,action=values[k,18:]) for k in keys}
    def capture(self):
        return dict(abi=ABI,**{k:(v.detach().cpu().clone() if torch.is_tensor(v) else v.copy()) for k in ("hist","prev","last_t","fresh","visual","text","hidden","previous_dt") for v in [getattr(self,k)]})
    def restore(self,p):
        if p["abi"]!=ABI:raise ValueError("Incompatible H06 boundary")
        for k,v in p.items():
            if k=="abi":continue
            dest=getattr(self,k)
            if torch.is_tensor(dest):dest.copy_(v)
            else:dest[:]=v
    def replay_prefix(self,k,point):
        from scripts.multimodal.mm05_rollout import _uncached_prefix
        # Explicit old-ABI boundary; always consume entire actual prefix, including sent references.
        if point["tick"]==0:return
        from scripts.multimodal.mm05_common import signature
        path=Path(point["path"])
        key=signature([ABI,self.representation_sha,self.id["high_sha"],self.limits,self.id["actuation_low_sha"],
              str(path.resolve()),path.stat().st_size,path.stat().st_mtime_ns,point["tick"],k,point.get("parent_sha256")])
        cache=ROOT/"A/frozen-prefixes"/self.representation_sha/key
        cache.parent.mkdir(parents=True,exist_ok=True)
        with cache.with_suffix(".lock").open("a") as guard:
            fcntl.flock(guard,fcntl.LOCK_EX)
            fields=("hist","prev","last_t","fresh","visual","text","previous_dt")
            if cache.exists():
                pack=torch.load(cache,map_location="cpu",weights_only=False)
                if pack["key"]!=key:raise ValueError("MM06 prefix cache mismatch")
                for name in fields:
                    value=getattr(self,name)
                    if torch.is_tensor(value):value[k].copy_(pack[name])
                    else:value[k]=pack[name]
                self.hidden[:,k].copy_(pack["hidden"])
                return
            self.adapter=True
            _uncached_prefix(self,k,point)
            pack={"key":key,"hidden":self.hidden[:,k].detach().cpu().clone()}
            for name in fields:
                v=getattr(self,name)[k]
                pack[name]=v.detach().cpu().clone() if torch.is_tensor(v) else v.copy()
            temp=cache.with_name("."+cache.name+f".{os.getpid()}")
            torch.save(pack,temp);temp.replace(cache)

