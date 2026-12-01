"""Matched window/recurrent/oracle BC with a frozen inherited wrist and text encoder."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from learning.multimodal.actor import MultimodalActor, Vocabulary
from learning.multimodal.mm03_task import load_task_actor
from scripts.multimodal.mm03_a_train import save, write_json

SCALES = [.5]*3+[.3]*3+[1.]*9+[.5,.5,.07,.1]+[.5]*4+[1.,2.,1.,1.,1.,1.,1.]
GEO = 23
OBS = 48+32+52+23+2
HIDDEN = 96
CHUNK = 32
BATCH = 8
SEEDS = (1701,1702,1703)
ENCODERS = ("rgb_encoder","depth_encoder","visual_projection","embedding","token_weight","text_projection")


class Belief(nn.Module):
    def __init__(self, variant):
        super().__init__()
        self.variant = variant
        self.frame = nn.Sequential(nn.Linear(OBS,96),nn.LayerNorm(96),nn.SiLU())
        if variant == "window":
            self.window = nn.Sequential(nn.Linear(96*10,HIDDEN),nn.LayerNorm(HIDDEN),nn.SiLU())
        else:
            self.memory = nn.GRU(96,HIDDEN,batch_first=True)
        self.geometry = nn.Linear(HIDDEN,len(SCALES)*2)
        self.head = nn.Sequential(nn.Linear(HIDDEN+2*GEO,128),nn.LayerNorm(128),nn.SiLU(),nn.Linear(128,9))
        self.register_buffer("scales",torch.tensor(SCALES))
        self.register_buffer("action_scale",torch.tensor([.07,.1]+[1.]*7))

    def sequence(self, observation, state=None, oracle=None):
        x=self.frame(observation)
        if self.variant=="window":
            prior=x[:,:1].expand(-1,9,-1) if state is None else state
            joined=torch.cat((prior,x),1)
            h=self.window(joined.unfold(1,10,1).transpose(-1,-2).flatten(2))
            next_state=joined[:,-9:]
        else:
            h,next_state=self.memory(x,state)
        geo,logvar=self.geometry(h).chunk(2,-1)
        logvar=logvar.clamp(-5.,3.)
        if self.variant=="oracle":
            if oracle is None:
                raise ValueError("Oracle diagnostic requires geometry from the matching native state")
            extra=torch.cat((oracle[...,:GEO]/self.scales[:GEO],torch.zeros_like(logvar[...,:GEO])),-1)
        elif self.variant=="belief":
            extra=torch.cat((geo[...,:GEO],logvar[...,:GEO]),-1)
        else:
            extra=h.new_zeros((*h.shape[:-1],2*GEO))
        high=self.head(torch.cat((h,extra),-1)).tanh()*self.action_scale
        return high,h,geo,logvar,next_state


def encoder_state(parent):
    return {k:v.cpu() for k,v in parent.state_dict().items()
            if k.startswith(tuple(n+"." for n in ENCODERS)) or
            k in ("numeric_tokens","proprio_mean","proprio_std","action_mean","action_std")}


def encode_input(enc,vision,text,p,prev,age,valid):
    return torch.cat((vision*valid,text,((p-enc.proprio_mean)/enc.proprio_std).clamp(-10,10),
                      ((prev-enc.action_mean)/enc.action_std).clamp(-10,10),age.clamp(0,1)/.1,valid),-1)


class OnlineBelief:
    @classmethod
    def load(cls,checkpoint,device="cpu"):
        pack=torch.load(checkpoint,map_location=device,weights_only=False)
        inst=cls()
        inst.device=torch.device(device)
        inst.vocab=Vocabulary(pack["vocabulary"])
        inst.enc=MultimodalActor(inst.vocab).to(device).eval()
        inst.enc.load_state_dict(pack["encoder"],strict=False)
        inst.model=Belief(pack["variant"]).to(device).eval()
        inst.model.load_state_dict(pack["model"])
        return inst

    @torch.inference_mode()
    def reset(self,text):
        self.h=self.visual=self.stamp=None
        self.text=self.enc.encode_text(torch.tensor([self.vocab.encode(text)],device=self.device))
        self.image_valid=0.

    @torch.inference_mode()
    def step(self,proprio,prev_action,image,now,image_time,oracle=None):
        def batch(x):
            return torch.as_tensor(x,device=self.device)[None]
        if image is not None and (self.stamp is None or abs(self.stamp-image_time)>1e-7):
            if image_time>now+1.e-7:
                raise ValueError("Noncausal wrist exposure")
            self.visual=self.enc.encode_visual(*(batch(a) for a in image))
            self.stamp=float(image_time)
            self.image_valid=1.
        v=self.visual if self.visual is not None else self.text.new_zeros((1,48))
        o=encode_input(self.enc,v,self.text,batch(proprio).float(),batch(prev_action).float(),
                       self.text.new_tensor([[now-self.stamp if self.stamp is not None else 0.]]),
                       self.text.new_tensor([[self.image_valid]]))
        geom=None if oracle is None else batch(oracle).float()[:,None]
        high,feature,_,_,self.h=self.model.sequence(o[:,None],self.h,geom)
        return feature[0,0].cpu().numpy(),high[0,0].cpu().numpy()


@torch.no_grad()
def episode_data(root,ep,enc,vocab,device):
    meta=json.loads((ep/"metadata.json").read_text())
    if meta["split"]!="train" or "evaluation" in meta.get("partition","") or meta.get("parent_clock_start_s",0.)!=0:
        raise ValueError(f"Non-training or non-frame0 episode {ep}")
    def arr(k):
        return np.load(ep/(k+".npy"),mmap_mode="r")
    req=arr("expert_request")
    n=len(req)
    with np.load(root/"C"/"labels"/(ep.parent.name+".npz")) as pack:
        if str(pack["source"])!=str(ep):
            raise ValueError("Geometry source mismatch")
        y=torch.tensor(pack["targets"],device=device)
        mask=torch.tensor(pack["mask"],device=device)
    images=[arr(k) for k in ("rgb","depth","depth_valid")]
    vision=torch.cat([enc.encode_visual(*(torch.tensor(a[i:i+128],device=device) for a in images))
                      for i in range(0,len(images[0]),128)])
    ids=np.asarray(arr("image_index")[:n])
    age=arr("t")[:n]-arr("image_t")[ids]
    if np.any(age < -1.e-7) or np.any(ids<0):
        raise ValueError(f"Invalid image times {ep}")
    text=enc.encode_text(torch.tensor([vocab.encode(meta["task_text"])],device=device)).expand(n,-1)
    def t(x):
        return torch.tensor(np.asarray(x),device=device,dtype=torch.float32)
    x=encode_input(enc,vision[torch.tensor(ids,device=device,dtype=torch.long)],text,
                   t(arr("proprio")[:n]),t(arr("previous_action")[:n]),t(age[:,None]),torch.ones(n,1,device=device))
    target=t(np.c_[req,arr("expert_action_target")[:,16:]])
    keep=np.array(arr("action_supervision_mask"),copy=True)&arr("valid_transition")&arr("expert_label_valid")
    if n!=len(y):
        raise ValueError("Target alignment mismatch")
    return x,y,mask,target,torch.tensor(keep,device=device)


def fit(args):
    device=torch.device("cuda")
    if args.seed not in SEEDS: raise ValueError(args.seed)
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    model=Belief(args.variant).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=.0004,weight_decay=1.e-4)
    enc,vocab,_=load_task_actor(args.encoder,device)
    enc.eval().requires_grad_(False)
    members=[Path(p) for p in json.loads(args.index.read_text())]
    if not members or len(set(members))!=len(members):
        raise ValueError("Expected a frozen, unique sequence membership")
    out=args.root/"C"/args.variant/f"seed{args.seed}"
    out.mkdir(parents=True,exist_ok=True)
    identity=hashlib.sha256(args.index.read_bytes()+args.encoder.read_bytes()).hexdigest()
    result=out/"result.json"
    if result.is_file():
        if json.loads(result.read_text())["identity"]!=identity: raise ValueError("Changed C inputs")
        return
    table=[episode_data(args.root,ep,enc,vocab,device) for ep in members]
    sampler=np.random.default_rng(args.seed)
    # A deterministic shuffled circular queue gives all methods the exact same
    # trajectories and ordering. Truncation carries only each episode's state.
    order=sampler.permutation(len(table)).tolist()
    cursor=0
    slots=[]
    def new_slot():
        nonlocal cursor,order
        if cursor == len(order):
            order=sampler.permutation(len(table)).tolist()
            cursor=0
        index=order[cursor]
        cursor+=1
        return [index,0,None]
    full=out/"full.pt"
    step0=0
    if full.is_file():
        p=torch.load(full,map_location=device,weights_only=False)
        if p["identity"]!=identity: raise ValueError("Changed C inputs")
        model.load_state_dict(p["model"]); opt.load_state_dict(p["optimizer"])
        order,cursor,slots=p["order"],p["cursor"],p["slots"]
        sampler.bit_generator.state=p["sampler"]
        step0=p["updates"]
        if step0==8000:
            write_json(result,dict(identity=identity,variant=args.variant,seed=args.seed,updates=8000,full=str(full)))
            return
    else:
        slots=[new_slot() for _ in range(BATCH)]
    for step in range(step0+1,8001):
        opt.zero_grad(set_to_none=True)
        # Pad only within a batch; masked tail positions do not enter either
        # objective and the hidden state of a finished episode is discarded.
        parts=[];states=[]
        for idx,pos,state in slots:
            arrays=table[idx]
            width=min(CHUNK,len(arrays[0])-pos)
            part=[v[pos:pos+width] for v in arrays]
            parts.append([F.pad(v,(0,0,0,CHUNK-width)) if v.ndim==2 else F.pad(v,(0,CHUNK-width)) for v in part])
            states.append(state)
        x,y,m,act,keep=[torch.stack(v) for v in zip(*parts)]
        if args.variant=="window":
            with torch.no_grad():
                starts=model.frame(x[:,:1]).expand(-1,9,-1)
            state=torch.cat([starts[i:i+1] if s is None else s for i,s in enumerate(states)],0)
        else:
            state=torch.cat([x.new_zeros(1,1,HIDDEN) if s is None else s for s in states],1)
        pred,_,geo,lv,next_hidden=model.sequence(x,state,y if args.variant=="oracle" else None)
        action_error=F.smooth_l1_loss(pred/model.action_scale,act/model.action_scale,reduction="none").mean(-1)
        bc=(action_error*keep).sum()/keep.sum().clamp_min(1)
        residual=F.smooth_l1_loss(geo,y/model.scales,reduction="none")
        aux=((residual*torch.exp(-lv)+.5*lv)*m).sum()/m.sum().clamp_min(1)
        loss=bc+.25*aux
        if not torch.isfinite(loss): raise FloatingPointError("Nonfinite sequence objective")
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        for i,(idx,pos,_) in enumerate(slots):
            nxt=pos+CHUNK
            if nxt>=len(table[idx][0]): slots[i]=new_slot()
            else:
                h=(next_hidden[i:i+1] if args.variant=="window" else next_hidden[:,i:i+1])
                slots[i]=[idx,nxt,h.detach().clone()]
        if step % 100==0 or step==1:
            save(full, dict(schema="MM04-causal-task-v1",seed=args.seed,variant=args.variant,
                identity=identity,updates=step,members=list(map(str,members)),model=model.state_dict(),
                encoder=encoder_state(enc),vocabulary=vocab.tokens,optimizer=opt.state_dict(),
                sampler=sampler.bit_generator.state,slots=slots,order=order,cursor=cursor,
                memory="frame zero reset; continuous 20 ms TBPTT; frozen exposure encoder",
                optimizer_config=dict(batch=BATCH,sequence=CHUNK,lr=.0004,weight_decay=.0001)))
            receipt=dict(identity=identity,variant=args.variant,seed=args.seed,updates=step,
                         supervised_bc=float(bc.detach()),geometry_nll=float(aux.detach()),full=str(full))
            write_json(out/"progress.json",receipt)
    write_json(result,receipt)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--root",required=True,type=Path)
    ap.add_argument("--index",required=True,type=Path)
    ap.add_argument("--encoder",required=True,type=Path)
    ap.add_argument("--seed",required=True,type=int)
    ap.add_argument("--variant",required=True,choices=("window","belief","oracle"))
    fit(ap.parse_args())

