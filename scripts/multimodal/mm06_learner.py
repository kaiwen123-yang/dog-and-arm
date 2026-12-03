"""Asymmetric physical-time twin Q and one jointly constrained actor step per registered credit."""
from copy import deepcopy
from pathlib import Path
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scripts.multimodal.mm04_de_learning import net
from scripts.multimodal.mm05_common import read,write
from scripts.multimodal.mm06_reward import ROOT

FIELDS=("state","next","priv","next_priv","low_features150","next_low_features150","act","proposal","reward","discount","phase")
def project(state,coords):
    from scripts.multimodal.mm06_policy import project as transform
    return transform(state,coords)

class Replay:
    """A fixed file per column and per block. Immutable committed intervals are sampled across rotation."""
    def __init__(self,segments,limit=131072):
        self.segments=[(Path(d),n) for d,n in segments if n]
        self.limit=limit;self.maps={};self.total=sum(n for _,n in self.segments)
        self.gpu={};self.cache_enabled=limit<=131072
        self.timing={"replay_bulk_transfer_s":0.,"replay_sample_s":0.,"replay_upload_s":0.}
    def _put_gpu(self,start,values):
        # Every block column has the same dtype and the ring position is an absolute
        # student decision ID. GPU residency never changes a draw or the durable corpus.
        size=len(values["state"]);pos=start%self.limit;first=min(size,self.limit-pos)
        for key,v in values.items():
            if key not in self.gpu:self.gpu[key]=torch.empty((self.limit,*v.shape[1:]),dtype=torch.float32,device="cuda")
            self.gpu[key][pos:pos+first].copy_(torch.from_numpy(np.array(v[:first],copy=True,order="C")))
            if first<size:self.gpu[key][:size-first].copy_(torch.from_numpy(np.array(v[first:],copy=True,order="C")))
    def _load_gpu(self):
        start=time.perf_counter();offset=0;left=max(0,self.total-self.limit)
        for folder,count in self.segments:
            begin=max(0,left-offset)
            if begin<count:
                # Stream into the ring in bounded contiguous pages; no full replay checkpoint.
                for i in range(begin,count,8192):
                    finish=min(count,i+8192);values={}
                    for k in FIELDS:
                        p=folder/(k+".npy")
                        if p not in self.maps:self.maps[p]=np.load(p,mmap_mode="r")
                        values[k]=self.maps[p][i:finish]
                    self._put_gpu(offset+i,values)
            offset+=count
        self.timing["replay_bulk_transfer_s"]+=time.perf_counter()-start
    def put(self,folder,index,rows):
        folder=Path(folder);folder.mkdir(exist_ok=True,parents=True)
        desc={k:list(rows[k].shape[1:]) for k in FIELDS}
        spec=folder/"schema.json"
        if spec.exists() and read(spec)!=desc:raise ValueError("Replay column ABI changed")
        if not spec.exists():write(spec,desc)
        n=len(rows["state"])
        if index+n>524288:raise ValueError("Block storage cap")
        for k in FIELDS:
            path=folder/(k+".npy")
            if path in self.maps and self.maps[path].flags.writeable:a=self.maps[path]
            else:
                a=np.lib.format.open_memmap(path,"r+" if path.exists() else "w+",dtype="f4",shape=(524288,*desc[k]))
                self.maps[path]=a
            a[index:index+n]=rows[k]
        if self.segments and self.segments[-1][0]==folder:
            if self.segments[-1][1]!=index:raise ValueError("Replay gap")
            self.segments[-1]=(folder,index+n)
        else:
            if index:raise ValueError("Unexpected replay segment offset")
            self.segments.append((folder,n))
        if self.gpu:
            t=time.perf_counter();self._put_gpu(self.total,rows);self.timing["replay_upload_s"]+=time.perf_counter()-t
        self.total+=n
    def batch(self,rng):
        indices=rng.integers(max(0,self.total-self.limit),self.total,256)
        if self.cache_enabled:
            if not self.gpu:self._load_gpu()
            start=time.perf_counter();idx=torch.as_tensor(indices%self.limit,device="cuda")
            selected={k:v[idx] for k,v in self.gpu.items()}
            self.timing["replay_sample_s"]+=time.perf_counter()-start
            return selected
        dest={}
        offset=0
        for folder,count in self.segments:
            match=np.where((indices>=offset)&(indices<offset+count))[0]
            if len(match):
                local=indices[match]-offset
                for k in FIELDS:
                    p=folder/(k+".npy")
                    if p not in self.maps:self.maps[p]=np.load(p,mmap_mode="r")
                    values=self.maps[p][local]
                    if k not in dest:dest[k]=np.empty((256,*values.shape[1:]),np.float32)
                    dest[k][match]=values
            offset+=count
        return {k:torch.as_tensor(v,device="cuda") for k,v in dest.items()}
    def pack(self):
        return [(str(d),n) for d,n in self.segments]

def critic_input(s,priv,low,act):
    return torch.cat((s,priv,low,act),-1)

class Learner:
    def __init__(self,actor,dim,privdim,seed=0):
        self.actor=deepcopy(actor).requires_grad_(True)
        self.q=nn.ModuleList([net(dim+privdim+150+9,1) for _ in range(2)]).cuda()
        self.target=deepcopy(self.actor).requires_grad_(False)
        self.q_target=deepcopy(self.q).requires_grad_(False)
        self.a_opt=torch.optim.Adam(self.actor.parameters(),lr=.0001,fused=True)
        self.q_opt=torch.optim.Adam(self.q.parameters(),lr=.0003,fused=True)
        self.noise=torch.Generator(device="cuda").manual_seed(seed+4211)
        self.counts=dict(warm_Q=0,Q=0,joint_actor=0,BC=0,pure_BC=0,H8=0)
        self.last={}
    def pack(self):
        return {k:getattr(self,k).state_dict() for k in ("actor","q","target","q_target","a_opt","q_opt")}|dict(counts=self.counts.copy(),noise=self.noise.get_state(),last=self.last)
    def load(self,p):
        for k in ("actor","q","target","q_target","a_opt","q_opt"):getattr(self,k).load_state_dict(p[k])
        self.noise.set_state(p["noise"].cpu());self.counts=p["counts"].copy();self.last=p["last"]
    @torch.no_grad()
    def soft_update(self):
        for src,dst in ((self.actor,self.target),(self.q,self.q_target)):
            torch._foreach_lerp_(list(dst.parameters()),list(src.parameters()),.005)
    def critic(self,b,warm=False):
        with torch.no_grad():
            eps=torch.randn(b["act"].shape,device="cuda",generator=self.noise).mul_(.05).clamp_(-.1,.1)
            a=project(b["next"],(self.target(b["next"])+eps).clamp(-1,1))
            n=critic_input(b["next"],b["next_priv"],b["next_low_features150"],a)
            y=b["reward"]+b["discount"]*torch.minimum(self.q_target[0](n)[:,0],self.q_target[1](n)[:,0])
        z=critic_input(b["state"],b["priv"],b["low_features150"],b["act"])
        loss=sum(F.smooth_l1_loss(q(z)[:,0],y) for q in self.q)
        self.q_opt.zero_grad(set_to_none=True);loss.backward();nn.utils.clip_grad_norm_(self.q.parameters(),10.);self.q_opt.step()
        self.counts["warm_Q" if warm else "Q"]+=1
        if warm:self.soft_update()
    def joint(self,b,bc,model_term=None):
        s,label=bc
        pred=project(s,self.actor(s))
        # Applied coordinates have independent base/joint/gripper normalization.
        width=s[:,-9:]-s[:,-18:-9]
        enabled=width>1e-7
        residual=2.*(pred-label)/width.clamp_min(1e-7)
        loss_per_axis=F.smooth_l1_loss(residual,torch.zeros_like(residual),reduction="none")
        bc_loss=(loss_per_axis*enabled).sum()/enabled.sum().clamp_min(1)
        loss=bc_loss
        if b is not None:
            self.q.requires_grad_(False)
            action=project(b["state"],self.actor(b["state"]))
            q=self.q[0](critic_input(b["state"],b["priv"],b["low_features150"],action))
            q_term=-.1*q.mean()/(q.detach().abs().mean()+.001)
            loss=loss+q_term
            if not self.counts["joint_actor"]%32:
                params=list(self.actor.parameters())
                gq=torch.cat([v.flatten() for v in torch.autograd.grad(q_term,params,retain_graph=True)])
                gbc=torch.cat([v.flatten() for v in torch.autograd.grad(bc_loss,params,retain_graph=True)])
                self.last=dict(q_gradient=float(gq.norm()),bc_gradient=float(gbc.norm()),
                    gradient_cos=float(F.cosine_similarity(gq[None],gbc[None])),q_mean=float(q.detach().mean()),
                    bc_loss=float(bc_loss.detach()),zero_width_fraction=float((~enabled).float().mean()),
                    proposal_saturation_fraction=float((self.actor(b["state"]).detach().abs()>=.999).float().mean()),applied_near_bound_fraction=float((action.abs()>=.999).float().mean()),
                    mean_applied_change=float((action.detach()-b["act"]).abs().mean()))
            if model_term:
                loss=loss+model_term(self.actor,b);self.counts["H8"]+=1
            self.counts["joint_actor"]+=1
        else:self.counts["pure_BC"]+=1
        self.a_opt.zero_grad(set_to_none=True);loss.backward()
        nn.utils.clip_grad_norm_(self.actor.parameters(),10.);self.a_opt.step()
        self.q.requires_grad_(True);self.counts["BC"]+=1
        self.soft_update()


@torch.no_grad()
def check_calibration(learner,folder,chunks):
    """Finite same-low ranking of solved student returns after the real warm critic."""
    rows=[read(p) for p in sorted((folder/"episodes").glob("*/result.json"))]
    groups={}
    for ep in rows:
        key=(ep["origin"],ep["ordered_event_count"],(ep["first_failure"] or {}).get("reason","completed"))
        if ep["terminated"] and len(groups.setdefault(key,[]))<3:groups[key].append(ep)
    keep={e["id"]:dict(origin=e["origin"],ordered_events=e["ordered_event_count"],
        failure=(e["first_failure"] or {}).get("reason"),return_sum=0.,factor=1.,decisions=0)
        for _,items in sorted(groups.items()) for e in items}
    for i in range(chunks):
        path=folder/f"rollouts/{i:05d}/rows.npz"
        with np.load(path) as a:
            ids=a["episode_id"];r=a["reward"];discount=a["discount"]
            for episode in set(ids)&keep.keys():
                rec=keep[episode];sel=np.flatnonzero(ids==episode)
                if not rec["decisions"]:
                    index=sel[0]
                    tensors=[torch.tensor(a[k][index],dtype=torch.float32,device="cuda")[None] for k in
                        ("state","priv","low_features150","act")]
                    q=learner.q[0](critic_input(*tensors)).item();rec["Q1_first_action"]=q
                for j in sel:
                    rec["return_sum"]+=rec["factor"]*float(r[j]);rec["factor"]*=float(discount[j]);rec["decisions"]+=1
    values=[];match=0;ties=0;pairs=0
    for episode,rec in keep.items():
        if rec["decisions"] and not rec["factor"]:values.append(dict(episode=episode,**rec))
    for i,one in enumerate(values):
        for two in values[i+1:]:
            if one["origin"]!=two["origin"]:continue
            order=(one["Q1_first_action"]-two["Q1_first_action"])*(one["return_sum"]-two["return_sum"])
            if not order:ties+=1;continue
            pairs+=1;match+=int(order>0.)
    write(folder/"Q-warm-ranking.json",dict(examples=values,comparable_within_origin_pairs=pairs,correct=match,ties=ties,
        Q_warm=learner.counts["warm_Q"],physics_substeps_added=0,optimizer_updates_added=0,
        scope="same-low completed student paths in prefill; old teacher histories do not enter online Q"))
