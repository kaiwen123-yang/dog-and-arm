"""Immutable causal episode features. Train memberships never include development or frozen roots."""
from collections import defaultdict
from functools import lru_cache
import fcntl
from pathlib import Path
import numpy as np
import torch
from scripts.multimodal.mm05_common import read,write,digest,signature
from scripts.multimodal.obs_actor import legal,language,imaging,ABI

GROUP=np.asarray([0,0,1,1,2,2,3,3,3,4,5,5])
def members(root,method,seed,round_id):
    source=[(p,"teacher") for p in sorted((root/"B/full").glob("*/result.json"))]
    for b in range(1,round_id+1):
        d=root/f"C/{method}/{seed}/r{b}/dagger"
        if not (d/"complete.json").exists():raise ValueError("Incomplete registered DAgger round")
        source += [(p,"student") for p in sorted(d.glob("*/result.json"))]
    out=[]
    for path,kind in source:
        res=read(path);ep=path.parent/"episode"
        if res["draw"]["split"]!="train" or res["origin"]!="frame0":raise ValueError("Nontraining physical draw in BC")
        if (ep/"high9_valid.npy").exists():
            out.append(dict(path=str(ep),id=signature(str(ep)),source=kind,side=res["side"],goal=res["goal"],draw=res["draw"]))
    return out

def feature_file(root,m,spec,device,vision):
    ep=Path(m["path"]);native=lambda key:np.load(ep/(key+".npy"),mmap_mode="r")
    key=signature([ABI,spec,m["path"],digest(ep/"metadata.json")])
    folder=root/"C/cache"/key;folder.mkdir(exist_ok=True,parents=True)
    with (folder/"writer.lock").open("a") as guard:
        fcntl.flock(guard,fcntl.LOCK_EX)
        if (folder/"complete.json").exists():return folder
        n=len(native("high9_valid"));t=native("t")[:n];ids=native("image_index")[:n].astype(int)
        if n==0:raise ValueError("Empty episode")
        dt=np.r_[.02,np.diff(t)];age=t-native("image_t")[ids]
        if np.any(dt<=0) or np.any(age < -1e-7) or np.any(age>.10001):raise ValueError("Invalid actual time/exposure")
        base=legal(native("proprio")[:n],native("previous_action")[:n],native("executor")[:n],
                   np.tile(language(m["side"],m["goal"]),(n,1)),age,dt)
        oracle=native("oracle")[:n]
        if vision is None:extra=oracle
        else:
            # A higher-resolution stored raw camera cannot substitute for another registered sensor.
            rgb,depth,valid=[native(x) for x in ("rgb","depth","depth_valid")]
            if tuple(rgb.shape[1:3])!=(spec["resolution"],)*2:
                from scripts.multimodal.obs_frames import episode_frames
                rgb,depth,valid=episode_frames(root,ep,spec["resolution"])
            chunks=[imaging(vision,rgb[i:i+32],depth[i:i+32],valid[i:i+32],device).cpu().numpy() for i in range(0,len(rgb),32)]
            extra=np.concatenate(chunks)[ids]
        y=native("expert9")[:n];ok=np.asarray(native("high9_valid"))&np.isfinite(y).all(1)
        arrays=dict(x=np.column_stack((base,extra)).astype("f"),y=np.asarray(y).astype("f"),
                    aux=np.asarray(oracle).astype("f"),phase=native("judge_phase").astype("i1"),
                    valid=ok,applied=np.asarray(native("high9_applied")).astype("f"))
        for name,arr in arrays.items():np.save(folder/(name+".npy"),arr)
        write(folder/"complete.json",dict(source=str(ep),draw=m["draw"],rows=n,valid=int(ok.sum()),actor_features=arrays["x"].shape[1]))
    return folder

@lru_cache(maxsize=48)
def cached_arrays(folder):
    # Six memory-mapped columns per active episode. D54 limits each process to
    # 1,024 open descriptors, while the registered corpus may contain thousands of episodes.
    return {k:np.load(folder/(k+".npy"),mmap_mode="c") for k in ("x","y","aux","phase","valid","applied")}

class ArrayView:
    def __init__(self,folder):
        self.folder=folder
        self.valid_count=read(folder/"complete.json")["valid"]
    def __getitem__(self,key):
        return cached_arrays(self.folder)[key]

class Data:
    def __init__(self,root,method,seed,round_id,spec,vision,device,allowed=None):
        self.root,self.method,self.seed,self.round,self.spec,self.vision,self.device=root,method,seed,round_id,spec,vision,device
        self.entries={};self.cells=defaultdict(list);self.refresh(allowed)
    def refresh(self,allowed=None):
        for m in members(self.root,self.method,self.seed,self.round):
            if (allowed is not None and m["id"] not in allowed) or m["id"] in self.entries:continue
            d=feature_file(self.root,m,self.spec,self.device,self.vision)
            a=ArrayView(d)
            self.entries[m["id"]]=(m,a)
            pose=m["draw"]["perturbation"]
            zone=min(2,int(3*max(abs(pose["dx"])/.04,abs(pose["dy"])/.04,abs(pose["yaw"])/4)))
            stage=GROUP[a["phase"]]
            err=np.max(np.abs(a["y"]-a["applied"])/np.array([.07,.08]+[1]*7),axis=1)
            error_band=np.digitize(err,[.05,.20]) if m["source"]=="student" else np.zeros(len(err),int)
            for ph in np.unique(stage):
                for band in np.unique(error_band[stage==ph]):
                    ix=np.flatnonzero(a["valid"]&(stage==ph)&(error_band==band))
                    if len(ix):self.cells[(m["source"],m["side"],m["goal"],int(ph),zone,int(band))].append((m["id"],ix))
        if not self.cells:raise ValueError("No valid causal shadow labels in new training rollouts")
    def membership(self):
        return [dict(id=k,path=v[0]["path"],source=v[0]["source"],valid=int(v[1].valid_count)) for k,v in sorted(self.entries.items())]
    def norm(self):
        xs=[];ys=[]
        for m,a in list(self.entries.values())[:32]:
            xs.append(a["x"][::8]);ys.append(a["aux"][::8])
        x,y=np.concatenate(xs),np.concatenate(ys)
        return dict(mean=x.mean(0),std=x.std(0).clip(.01),aux_mean=y.mean(0),aux_std=y.std(0).clip(.01))

class Segments:
    """Contiguous causal hidden through sampled stage cells, with gradient detached between updates."""
    def __init__(self,data,seed,prior=None):
        self.data=data;self.rng=np.random.default_rng(seed);self.lanes={};self.pending=[]
        if prior:
            self.rng.bit_generator.state=prior["rng"];self.pending=prior["pending"]
            self.lanes={k:(src,cursor,tick,hidden.to(data.device)) for k,(src,cursor,tick,hidden) in prior["lanes"].items()}
    def pack(self):
        return dict(rng=self.rng.bit_generator.state,pending=self.pending,
                    lanes={k:(src,cursor,tick,h.detach().cpu()) for k,(src,cursor,tick,h) in self.lanes.items()})
    def next_batch(self,model):
        cells=self.data.cells;requests=[];used=set();total=0
        while total<256:
            if not self.pending:
                keys=sorted(cells)
                if self.data.round and any(k[0]=="student" for k in keys):
                    teacher=[k for k in keys if k[0]=="teacher"]
                    student=[k for k in keys if k[0]=="student"]
                    # Equal source turns. Inside each source, cycle task, phase, pose and actual command error cells.
                    series=[]
                    for subset in (teacher,student):
                        rows=[]
                        while len(rows)<max(len(teacher),len(student)):
                            rows += [subset[i] for i in self.rng.permutation(len(subset))]
                        series.append(rows)
                    n=max(len(teacher),len(student))
                    self.pending=[k for pair in zip(series[0][:n],series[1][:n]) for k in pair]
                else:self.pending=[keys[i] for i in self.rng.permutation(len(keys))]
            key=self.pending.pop()
            # Do not reuse the same carry before this batch updates its state.
            if key in used:
                if len(used)==len(cells):break
                continue
            used.add(key);choices=cells[key]
            if key in self.lanes:
                epi,cursor,left,h=self.lanes[key];hits=next(ix for eid,ix in choices if eid==epi)
            else:
                epi,hits=choices[int(self.rng.integers(len(choices)))];cursor=0;left=0;h=None
            a=self.data.entries[epi][1]
            row=int(hits[cursor])
            # No real past is skipped even when the labelled stage starts late.
            x=a["x"]
            if h is None:h=torch.zeros(1,1,128,device=self.data.device)
            with torch.no_grad():
                for i in range(left,row,512):
                    _,h=model.recurrent(torch.as_tensor(x[None,i:min(row,i+512)],device=self.data.device),h)
            stop=min(len(hits),cursor+min(32,256-total),int(np.searchsorted(hits,row+128)))
            rows=hits[cursor:stop];end=rows[-1]+1
            requests.append((key,epi,stop,len(hits),int(end),h,torch.as_tensor(x[row:end],device=self.data.device),rows-row,
                             a["y"][rows],a["aux"][rows],a["phase"][rows]))
            total+=len(rows)
        if not requests:raise ValueError("No supervised sequence returned")
        return requests
    def loss(self,model,norm):
        requests=self.next_batch(model)
        seq=torch.nn.utils.rnn.pad_sequence([v[6] for v in requests],batch_first=True)
        y,_=model.recurrent(seq,torch.cat([v[5] for v in requests],1))
        feats=[];labels=[];aux=[];stages=[]
        for i,(k,src,pos,n,end,h,x,rows,b,c,d) in enumerate(requests):
            feats.append(y[i,rows]);labels.append(b);aux.append(c);stages.append(d)
            if pos==n:self.lanes.pop(k,None)
            else:self.lanes[k]=(src,pos,end,y[i:i+1,len(x)-1].detach().clone()[None])
        hidden=torch.cat(feats)
        cv=lambda vs:torch.as_tensor(np.concatenate(vs),device=self.data.device)
        target=cv(labels);geo=(cv(aux)-norm[0])/norm[1];phase=cv(stages).long()
        act=model.actions(hidden)
        error=(act-target)/model.scale
        per_axis=torch.nn.functional.smooth_l1_loss(error,torch.zeros_like(act),beta=.1,reduction="none")
        base_loss=per_axis[:,:2].mean();arm_loss=per_axis[:,2:8].mean();jaw_loss=per_axis[:,8].mean()
        loss=(base_loss+arm_loss+jaw_loss)/3 if self.data.round else per_axis.mean()
        geom=torch.nn.functional.smooth_l1_loss(model.geometry(hidden),geo.clamp(-10,10))
        stage=torch.nn.functional.cross_entropy(model.stage(hidden),phase)
        student_rows=sum(len(v[7]) for v in requests if v[0][0]=="student")
        return loss+.08*geom+.03*stage,dict(action_loss=float(loss.detach()),student_rows=student_rows,teacher_rows=len(target)-student_rows,
            base_loss=float(base_loss.detach()),arm_loss=float(arm_loss.detach()),jaw_loss=float(jaw_loss.detach()),geometry_loss=float(geom.detach()),phase_loss=float(stage.detach()),valid=len(target))

