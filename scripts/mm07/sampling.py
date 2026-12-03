"""Matched targets for A/B/C. Every batch contains 32 real eight-decision training spans."""
from collections import defaultdict,Counter
from functools import lru_cache
import fcntl
import numpy as np
import torch
from torch.nn.utils.rnn import pack_padded_sequence
from torch.nn import functional as F
from scripts.mm07.common import ROOT,read,write,signature

@lru_cache(maxsize=96)
def arrays(key):
    d=ROOT/"data/shards"/key
    return {k:np.load(d/(k+".npy"),mmap_mode="r") for k in ("x","y","phase","valid","teacher")}

def cohort(rung,seed=0):
    base=read(ROOT/"data/base.json")
    folder=ROOT/"data/cohorts";folder.mkdir(exist_ok=True)
    p=folder/f"u{rung}.json"
    with (folder/"lock").open("a") as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        if not p.exists():
            extra=[]
            if rung>4096:
                for path in sorted((ROOT/"data/new").glob("*.json")):
                    extra.append(read(path))
            keys=[m["key"] for m in base["members"]+extra]
            write(p,dict(keys=keys,sha=signature(keys),normalizer_source=base["sha256"],rung=rung))
        return read(p),base

class Sampler:
    def __init__(self,members,seed,device,probe=False):
        self.rng=np.random.default_rng(seed)
        self.device=device;self.cells=defaultdict(list);self.lanes=[None]*32
        self.counts=Counter();self.members={m["key"]:m for m in members};self.burn=0
        for m in members:
            a=arrays(m["key"]);valid=a["valid"];phase=a["phase"]
            if len(valid)<8:continue
            # Every target must be legal at its actual state. The block stays within one phase.
            ix=np.flatnonzero(np.convolve(valid.astype("i1"),np.ones(8,"i1"),"valid")==8)
            ix=ix[phase[ix]==phase[ix+7]]
            for ph in np.unique(phase[ix]):
                rows=ix[phase[ix]==ph]
                src="teacher" if m["source"] in ("teacher","clean_teacher_suffix") else "student"
                self.cells[(src,m["task"],int(ph))].append((m["key"],rows))
        self.keys={kind:sorted(k for k in self.cells if k[0]==kind) for kind in ("teacher","student")}
        if not self.keys["teacher"]:raise ValueError("No legal teacher spans")
        self.queues={"teacher":[],"student":[]}
    def reset_lane(self,i):
        kind="teacher" if i%2==0 or not self.keys["student"] else "student"
        queue=self.queues[kind]
        if not queue:queue.extend(self.keys[kind][j] for j in self.rng.permutation(len(self.keys[kind])))
        key=queue.pop()
        options=self.cells[key];ix=int(self.rng.integers(len(options)))
        epi,rows=options[ix];pos=int(self.rng.integers(len(rows)))
        self.lanes[i]=dict(cell=key,epi=epi,choice=ix,pos=pos,clock=0,h=None,life=32)
    def state(self):
        return dict(rng=self.rng.bit_generator.state,queues=self.queues,counts=dict(self.counts),burn=self.burn,
                    lanes=[None if l is None else l|{"h":None if l["h"] is None else l["h"].detach().cpu()} for l in self.lanes])
    def restore(self,p):
        self.rng.bit_generator.state=p["rng"];self.queues=p["queues"];self.counts=Counter(p["counts"]);self.burn=p["burn"]
        self.lanes=[None if l is None else l|{"h":None if l["h"] is None else l["h"].to(self.device)} for l in p["lanes"]]
    def loss(self,net):
        frames=[];ys=[];masks=[];stages=[];gaps=[];seats=[];hs=[]
        for i,l in enumerate(self.lanes):
            if l is None:self.reset_lane(i)
            l=self.lanes[i];epi,rows=self.cells[l["cell"]][l["choice"]]
            if epi!=l["epi"]:raise ValueError("Sampler membership drift")
            row=int(rows[l["pos"]]);a=arrays(epi)
            h=l["h"] if l["h"] is not None else torch.zeros(1,1,128,device=self.device)
            hs.append(h)
            if row>l["clock"]:
                seats.append(i);gaps.append(np.array(a["x"][l["clock"]:row]));self.burn+=row-l["clock"]
            frames.append(a["x"][row:row+8]);ys.append(a["y"][row:row+8]);stages.append(a["phase"][row:row+8]);masks.append(bool(a["teacher"][row:row+8].all()))
            self.counts[l["cell"]]+=8
            l["clock"]=row+8;l["pos"]=int(np.searchsorted(rows,row+8));l["life"]-=1
            if l["pos"]>=len(rows) or l["life"]==0:self.lanes[i]=None
        hidden=torch.cat(hs,1)
        if gaps:
            with torch.no_grad():
                padded=torch.nn.utils.rnn.pad_sequence([torch.as_tensor(g) for g in gaps],batch_first=True).to(self.device)
                enc=net.input(((padded-net.mean)/net.std).clamp(-12,12))
                packed=pack_padded_sequence(enc,[len(g) for g in gaps],batch_first=True,enforce_sorted=False)
                _,h=net.memory(packed,hidden[:,seats].contiguous())
                hidden[:,seats]=h
        t=lambda v:torch.as_tensor(np.stack(v),device=self.device)
        x=t(frames);lab=t(ys);stage=t(stages).long()
        y,h=net.recurrent(x,hidden)
        for i,l in enumerate(self.lanes):
            if l is not None:l["h"]=h[:,i:i+1].detach().clone()
        pred=net.decode(y,x)
        if net.horizon==8:
            choose=torch.as_tensor(masks,device=self.device)[:,None,None]
            action=torch.where(choose,pred[:,0,:,:],pred[:,:,0,:])
        else:action=pred[:,:,0,:]
        diff=(action-lab)/net.scale
        axis=F.smooth_l1_loss(diff,torch.zeros_like(diff),beta=.1,reduction="none").mean((0,1))
        loss=(axis[:2].mean()+axis[2:8].mean()+axis[8])/3
        geo=((x[...,85:110]-net.mean[85:110])/net.std[85:110]).clamp(-10,10)
        loss=loss+.08*F.smooth_l1_loss(net.geometry(y),geo)+.03*F.cross_entropy(net.stage(y).flatten(0,1),stage.flatten())
        return loss,256
