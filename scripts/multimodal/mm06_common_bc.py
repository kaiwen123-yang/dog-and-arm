"""Common H06 fitting, immutable balanced member order, and seeded downstream BC pool."""
import argparse
from collections import defaultdict
from pathlib import Path
import fcntl
import os
import shutil
import subprocess
import sys
import numpy as np
import torch
from torch.nn import functional as F
from scripts.multimodal.mm05_common import write,read,signature,digest,TRAIN,TASKS
from scripts.multimodal.mm06_policy import ABI,ROOT,STATE_DIM,Memory06,Head06,initial,precision,project,teacher_project
from scripts.multimodal.mm06_features import manifest,prepare,arrays,PHASE_GROUP

def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name("."+path.name+f".{os.getpid()}.part")
    torch.save(value,temp);temp.replace(path)

def center(seed):
    return ROOT/f"H06-common/{seed}"

def stratum(row,stage):
    return (row["scene"],row["side"],int(row["goal"]),int(stage),row["source"])

def load_data(seed,limits,device):
    members=manifest()["episodes"];data=[];cells=defaultdict(list)
    for m in members:
        if m["source"]=="fixed-public":continue
        a=arrays(seed,m,limits)
        tensor={k:torch.as_tensor(a[k],device=device) for k in ("x","aux","mask","teacher")}
        entry=dict(meta=m,arrays=tensor)
        idx=len(data);data.append(entry)
        for stage in range(6):
            hits=np.flatnonzero((a["stage"]==stage)&a["valid"])
            if len(hits):
                cells[stratum(m,stage)].append((idx,hits))
    return data,dict(cells)

def cover(data,cells):
    sources=sorted({r["meta"]["source"] for r in data})
    return [dict(scene=scene,side=side,goal=goal,stage=stage,source=src,trajectories=len(m),
                 valid_rows=sum(len(idx) for _,idx in m),available=bool(m)) for scene in TRAIN for side,goal in TASKS
            for stage in range(6) for src in sources for m in [cells.get((scene,side,goal,stage,src),[])]]

class Segments:
    """Rotate stage/source cells, advancing actual trajectories with a carried TBPTT state."""
    def __init__(self,data,cells,seed,state):
        self.data=data;self.cells=cells;self.keys=sorted(cells)
        self.rng=np.random.default_rng(seed)
        self.lanes={};self.round=0;self.order=[]
        if state:
            self.rng.bit_generator.state=state["rng"];self.round=state["round"];self.order=state["order"]
            self.lanes={k:(a,b,c,h.to("cuda")) for k,(a,b,c,h) in state["lanes"].items()}
    def pack(self):
        return dict(rng=self.rng.bit_generator.state,round=self.round,order=self.order,
                    lanes={k:(a,b,c,h.cpu()) for k,(a,b,c,h) in self.lanes.items()})
    def step(self,memory,head):
        chunks=[];prefixes=[];labels=[];sizes=[];keylist=[]
        remaining=256;used=set()
        while remaining:
            if not self.order:self.order=self.rng.permutation(len(self.keys)).tolist()
            key=self.keys[self.order.pop()]
            if key in used:continue
            used.add(key)
            choices=self.cells[key]
            if key in self.lanes:
                src,offset,start,h=self.lanes[key]
            else:
                src=int(self.rng.integers(len(choices)));offset=start=0;h=None
            epi,hits=choices[src];raw=self.data[epi]["arrays"]
            row0=int(hits[offset])
            if h is None:
                start=row0
                with torch.no_grad():
                    h=torch.zeros(1,1,96,device="cuda")
                    for p in range(0,row0,512):
                        _,h=memory(raw["x"][None,p:min(row0,p+512)],h)
            # Long label gaps are still physically present between paid decisions.
            # Recurrent burn-in uses the identical recorded causal observations.
            if row0-start>64:
                with torch.no_grad():
                    for p in range(start,row0,512):
                        _,h=memory(raw["x"][None,p:min(row0,p+512)],h)
                start=row0
            stop=min(len(hits),offset+min(16,remaining),np.searchsorted(hits,start+128))
            take=hits[offset:stop]
            if not len(take):raise RuntimeError("Empty valid BC segment")
            end=int(take[-1])+1
            sample=take;remaining-=len(take)
            chunks.append(raw["x"][start:end]);prefixes.append(h);sizes.append(end-start)
            labels.append((sample-start,raw["teacher"][sample],raw["aux"][sample],raw["mask"][sample]))
            keylist.append((key,src,stop,end,len(hits),len(take)))
        padded=torch.nn.utils.rnn.pad_sequence(chunks,batch_first=True)
        y,_=memory(padded,torch.cat(prefixes,1))
        lanes=torch.as_tensor(np.concatenate([np.full(len(e[0]),i) for i,e in enumerate(labels)]),device="cuda")
        indices=torch.as_tensor(np.concatenate([e[0] for e in labels]),device="cuda")
        e=padded[lanes,indices,-18:];st=torch.cat((y[lanes,indices],e),-1)
        expert,aux,mask=[torch.cat([row[i] for row in labels]) for i in (1,2,3)]
        coords=head(st);pred=project(st,coords);target=teacher_project(st,expert)
        # Range-scaled applied loss; mask zero-width axes.
        width=e[...,9:]-e[...,:9];enabled=width>1e-7
        scaled=(pred-target)/width.clamp_min(1e-7)*2
        dim_loss=F.smooth_l1_loss(scaled,torch.zeros_like(scaled),reduction="none")
        bc=(dim_loss*enabled).sum()/enabled.sum().clamp_min(1)
        estimate=memory.geometry(y[lanes,indices]);error=F.smooth_l1_loss(estimate,aux,reduction="none")
        aux_loss=(error*mask).sum()/mask.sum().clamp_min(1)
        for i,(key,src,offset,end,total,_) in enumerate(keylist):
            if offset==total:self.lanes.pop(key,None)
            else:self.lanes[key]=(src,offset,end,y[i:i+1,sizes[i]-1].detach().unsqueeze(0).clone())
        self.round+=1
        return bc+.2*aux_loss,dict(bc=float(bc.detach()),geometry=float(error[...,:23].mean().detach()),
            risk=float(error[...,25:27].mean().detach()),progress=float(error[...,-1].mean().detach()),
            normalized_aux=float(aux_loss.detach()),saturation=float((~enabled).float().mean().detach()),
            cell_losses=[(list(k[0]),k[-1],float(chunk.detach().mean())) for k,chunk in zip(keylist,dim_loss.split([k[-1] for k in keylist]),strict=True)])

def load_checkpoint(path):
    return torch.load(path,map_location="cpu",weights_only=False)
def eval_half(seed,block,path):
    p=ROOT/f"F/eval/common/H06-common/{seed}/block{block}/cases.json"
    if not p.exists():
        subprocess.run([sys.executable,"-u","-m","scripts.multimodal.mm06_eval","common","--seed",str(seed),"--block",str(block),"--policy",str(path)],check=True)
    return read(p)

def train(seed):
    folder=center(seed);folder.mkdir(exist_ok=True,parents=True)
    with (folder/"train.lock").open("a") as guard:
        fcntl.flock(guard,fcntl.LOCK_EX)
        if (folder/"best.json").exists():return
        precision();torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
        if not (ROOT/f"A/features/{seed}/ready.json").exists():prepare(seed)
        limits=read(ROOT/"B/interface/frozen.json")["limits"]
        data,cells=load_data(seed,limits,"cuda");m=Memory06().cuda();head=Head06().cuda()
        opt=torch.optim.Adam([*m.parameters(),*head.parameters()],lr=.0001)
        checkpoint=folder/"resume.pt";p=load_checkpoint(checkpoint) if checkpoint.exists() else None
        cfg=signature([ABI,limits,manifest()["sha"],seed])
        cumulative=defaultdict(lambda:[0,0.])
        if p:
            if p["config_sha"]!=cfg:raise ValueError("Changed H06 recipe")
            m.load_state_dict(p["memory"]);head.load_state_dict(p["head"]);opt.load_state_dict(p["optimizer"])
            torch.set_rng_state(p["torch_rng"]);torch.cuda.set_rng_state_all(p["cuda_rng"])
            cumulative.update(p["cell_account"])
        seg=Segments(data,cells,seed,p["segments"] if p else None)
        write(folder/"coverage.json",cover(data,cells))
        count=p["updates"] if p else 0
        inflight=folder/"updating.json"
        if inflight.exists() and read(inflight)["update"]>count:
            raise RuntimeError("Uncommitted common BC update. Preserve paid/unknown ledger before recovery.")
        def snapshot(n):
            return dict(abi=ABI,seed=seed,updates=n,valid_decisions=256*n,identity=initial(seed),limits=limits,
                        memory=m.state_dict(),head=head.state_dict(),optimizer=opt.state_dict(),segments=seg.pack(),
                        config_sha=cfg,source_sha=manifest()["sha"],torch_rng=torch.get_rng_state(),
                        cuda_rng=torch.cuda.get_rng_state_all(),cell_account=dict(cumulative),
                        frozen_for_main=["H9 spatial 4x4 RGB-D, language, proprio history, normalization","H06 input, GRU, relative geometry, risk and progress","selected old-low"],
                        main_trainable=["H06 action head","independent Q1/Q2"])
        for block in (1,2):
            for u in range(max(count+1,(block-1)*4096+1),block*4096+1):
                loss,stats=seg.step(m,head);opt.zero_grad(set_to_none=True);loss.backward()
                torch.nn.utils.clip_grad_norm_([*m.parameters(),*head.parameters()],1.)
                if not torch.isfinite(loss):raise ValueError("Nonfinite H06 BC loss")
                write(inflight,dict(update=u))
                opt.step()
                for cell,number,value in stats.pop("cell_losses"):
                    tally=cumulative[tuple(cell)];tally[0]+=number;tally[1]+=number*value
                # The complete optimizer and lane state is committed before acknowledging this update.
                save(checkpoint,snapshot(u));count=u
                if u==1 or u%64==0:
                    write(folder/"progress.json",dict(seed=seed,updates=u,batch=256,valid_decisions=u*256,**stats))
                    print("H06",seed,u,stats,flush=True)
            path=folder/f"half{block}.pt"
            if not path.exists():
                if count!=block*4096:raise ValueError("Missing historical half checkpoint")
                os.link(checkpoint,path)
            eval_half(seed,block,path)
        scores=[eval_half(seed,i,folder/f"half{i}.pt")["selection_tuple"] for i in (1,2)]
        best=max(range(2),key=lambda k:scores[k])+1
        if not (folder/"best.pt").exists():os.link(folder/f"half{best}.pt",folder/"best.pt")
        write(folder/"cell-loss.json",[dict(cell=list(k),valid_decisions=v[0],mean_loss=v[1]/v[0]) for k,v in cumulative.items()])
        write(folder/"best.json",dict(seed=seed,updates=count,selected_half=best,scores=scores,sha256=digest(folder/"best.pt"),path=str(folder/"best.pt"),latest=str(folder/"half2.pt")))

@torch.no_grad()
def frozen_rows(seed,package):
    checkpoint=load_checkpoint(package)
    m=Memory06().cuda().eval();m.load_state_dict(checkpoint["memory"])
    key=signature([digest(package),manifest()["sha"],ABI])
    folder=center(seed)/"frozen-representation"/key;folder.mkdir(parents=True,exist_ok=True)
    members=[r for r in manifest()["episodes"] if r["source"]!="fixed-public"]
    with (folder/"cache.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for row in members:
            path=folder/(row["id"]+".npz")
            if path.exists():continue
            a=arrays(seed,row,checkpoint["limits"]);x=torch.as_tensor(a["x"],device="cuda")
            # All rows of this complete deployment prefix are scanned at one padded16 tick at a time.
            from scripts.multimodal.mm05_task_graph import Graph
            if not hasattr(m,"_graph"):
                m._xx=torch.zeros(16,1,x.shape[-1],device="cuda");m._hh=torch.zeros(1,16,96,device="cuda")
                m._graph=Graph(lambda:m(m._xx,m._hh))
            hidden=m._hh;hidden.zero_();states=torch.empty(len(x),96,device="cuda")
            for i in range(len(x)):
                m._xx[0,0].copy_(x[i]);v,nh=m._graph.replay();states[i].copy_(v[0,0]);hidden.copy_(nh)
            keep=a["valid"];st=np.column_stack((states.cpu().numpy(),a["e"]))
            tmp=path.with_suffix(".part")
            with tmp.open("wb") as f:np.savez(f,state=st[keep],teacher=a["teacher"][keep],stage=a["stage"][keep])
            tmp.replace(path)
    return [(row,folder/(row["id"]+".npz")) for row in members]

class BCPool:
    """Seal same-parent samples once per block, then load their contiguous GPU tensors."""
    def __init__(self,seed,block,device="cuda"):
        self.seed=seed;self.block=block;self.device=torch.device(device)
        folder=ROOT/f"D/frozen-BC-members/{seed}/block{block}";folder.mkdir(parents=True,exist_ok=True)
        path=folder/"members.json"
        with (folder/"build.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            if not path.exists():self._build(folder)
            meta=read(path)
        self.signature=meta["sha"];self.keys=[tuple(k) for k in meta["cells"]]
        self.counts=np.asarray(meta["rows_per_cell"],np.int64)
        self.offsets=np.r_[0,np.cumsum(self.counts)[:-1]]
        def device_array(name):
            a=np.load(folder/(name+".npy"),mmap_mode="c")
            if len(a)!=int(self.counts.sum()):raise ValueError("Invalid frozen BC cache length")
            return torch.from_numpy(a).to(self.device)
        self.state=device_array("state");self.target=device_array("teacher")
        self.cells=list(zip(self.offsets,self.counts))
    def _build(self,folder):
        seed=self.seed;block=self.block
        package=center(seed)/"best.pt"
        descriptors=[dict(kind="parent",path=str(package),sha256=digest(package))]
        pieces=defaultdict(list)
        for row,path in frozen_rows(seed,package):
            with np.load(path) as p:
                x,y,stage=p["state"],p["teacher"],p["stage"]
                for g in np.unique(stage):
                    sel=stage==g;pieces[stratum(row,g)].append((x[sel],y[sel]))
            descriptors.append(dict(kind="common",path=str(path),sha256=digest(path)))
        if block>1:
            prior=block-1
            if block==4 and "M06-BC" not in read(ROOT/"F/continuation.json")["extend"]:
                prior=2
            base=ROOT/f"D/main/M06-BC/{seed}/block{prior}"
            if not (base/"complete.json").exists():raise FileNotFoundError("BC membership before common boundary: "+str(base))
            files=sorted((base/"rollouts").glob("*/rows.npz"))
            if not files:raise FileNotFoundError("Missing retained BC corrections: "+str(base))
            descriptors.append(dict(kind="boundary",path=str(base/"complete.json"),sha256=digest(base/"complete.json")))
            for path in files:
                with np.load(path) as p:
                    valid=p["valid"].astype(bool);x,y=p["state"][valid],p["teacher_proposal"][valid]
                    stage=PHASE_GROUP[p["phase"][valid].astype(int)]
                    counts=defaultdict(list)
                    for i,(sc,sd,g,st) in enumerate(zip(p["scene"][valid],p["side"][valid],p["goal"][valid],stage,strict=True)):
                        counts[(str(sc),str(sd),int(g),int(st),"H06-student-corrections")].append(i)
                    for key,idx in counts.items():pieces[key].append((x[idx],y[idx]))
                descriptors.append(dict(kind="corrective",path=str(path),sha256=digest(path)))
        keys=sorted(pieces)
        counts=[sum(len(a) for a,b in pieces[k]) for k in keys]
        total=sum(counts)
        states=np.lib.format.open_memmap(folder/"state.part",mode="w+",shape=(total,STATE_DIM),dtype="f")
        teachers=np.lib.format.open_memmap(folder/"teacher.part",mode="w+",shape=(total,9),dtype="f")
        cur=0
        for key in keys:
            for x,y in pieces.pop(key):
                n=len(x);states[cur:cur+n]=x;teachers[cur:cur+n]=y;cur+=n
        states.flush();teachers.flush();del states,teachers
        for name in ("state","teacher"):(folder/(name+".part")).replace(folder/(name+".npy"))
        hashes={name:digest(folder/(name+".npy")) for name in ("state","teacher")}
        ident=signature([seed,block,ABI,descriptors,hashes,keys,counts])
        rec=dict(sha=ident,files=descriptors,cache_sha256=hashes,rows_per_cell=counts,cells=[list(k) for k in keys],
                 batch=256,sampling="fixed seeded stratified permutations",seed=seed,block=block)
        write(folder/"members.json",rec)
        write(ROOT/f"D/frozen-BC-members/{seed}-block{block}.json",dict(sha=ident,manifest=str(folder/"members.json"),batch=256))
    def batch(self,index,raw=False):
        rng=np.random.default_rng(np.random.SeedSequence([self.seed,self.block,int(index),406]))
        order=rng.permutation(len(self.keys));cell=np.resize(order,256);rng.shuffle(cell)
        selected=self.offsets[cell]+rng.integers(self.counts[cell])
        idx=torch.as_tensor(selected,device=self.device)
        x=self.state.index_select(0,idx);y=self.target.index_select(0,idx)
        return x,y if raw else teacher_project(x,y)
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("cmd",choices=("train",));ap.add_argument("--seed",type=int,required=True)
    train(ap.parse_args().seed)

