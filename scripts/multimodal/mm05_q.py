"""Same-actuation Q9, actual-duration bootstrapping and time-aware GAE."""
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from scripts.multimodal.mm04_de_learning import Learner,net
from scripts.multimodal.mm05_common import *


def row(identity,episode,source,a,b,start,end,goal,truncated=False):
    if source!="student": raise ValueError("Q requires actions actually executed by the frozen learned low")
    if not np.allclose(a["action"][16:],a["act"][2:],atol=1e-7): raise ValueError("High/physical action mismatch")
    steps=int(end["steps"]-start["steps"])
    terminal=bool(end["done"])
    boot,_=masks(steps,terminal,truncated)
    rt=terms(start,end,a["action"],goal)
    solved=np.zeros((10,23),np.float32);solved[:steps]=end["applied_ctrl"]
    return dict(solved_actuator_ctrl=solved,state=a["state"],base=a["base"],act=a["act"],next=b["state"],next_base=b["base"],
      low_features150=a["low_features150"],next_low_features150=b["low_features150"],
      high_request_raw=a["high_request_raw"],high_request_applied=a["act"]*SCALE,
      physical_action_applied=end["physical_action_applied"],normalized_physical=a["action"],
      obs=a["causal"],next_obs=b["causal"],substeps=steps,actual_dt=.002*steps,
      reward=sum(rt.values()),reward_terms=np.array(list(rt.values()),np.float32),discount=boot,
      terminated=terminal,truncated=truncated,failure_reason=(end["failure"] or {}).get("reason",""),
      episode_id=episode,source=source,actuation_low_sha=identity["actuation_low_sha"],
      label=np.asarray(start.get("expert",np.zeros(9)),np.float32)/SCALE,valid=start.get("expert_valid",False),
      phase=start["phase"],next_phase=end["phase"],wheel_min=end["wheel_min"],wheel_max=end["wheels"],
      unloaded_s=end["unloaded_s"],unloaded_counter=end["unloaded_counter"],bilateral_substeps=end["bilateral_substeps"],
      next_priv=np.r_[end["wheels"],end["wheel_min"],end["unloaded_s"],end["force"],end["object"]].astype("f"))


class Q9(Learner):
    def __init__(self,dim,device):
        super().__init__(dim,device)
        from copy import deepcopy
        self.actor.yaw_limit=1.;self.a_target.yaw_limit=1.
        self.critics=nn.ModuleList([net(dim+150+9,1),net(dim+150+9,1)]).to(device)
        self.q_target=deepcopy(self.critics).requires_grad_(False)
        self.q_opt=torch.optim.Adam(self.critics.parameters(),lr=.0003)

    def critic_step(self,batch,warm=False):
        keys=("state","low_features150","act","next","next_low_features150","next_base","reward","discount")
        action=batch["act"]
        noise=torch.randn(action.shape,device=action.device,dtype=action.dtype,generator=getattr(self,"noise_draw",None))
        values=tuple(batch[k] for k in keys)+(noise,)
        def objective(s,low,act,ns,nlow,nb,r,d,noise):
            with torch.no_grad():
                target_action=self.a_target.compose(ns,nb,(noise*.05).clamp(-.10,.10))
                n=torch.cat((ns,nlow,target_action),-1)
                target=r+d*torch.minimum(*(q(n)[:,0] for q in self.q_target))
            inp=torch.cat((s,low,act),-1)
            return sum(F.smooth_l1_loss(q(inp)[:,0],target) for q in self.critics)
        if not self.backward_graph.run("mm05-Q9",self.critics.parameters(),values,objective):
            self.q_opt.zero_grad(set_to_none=True);objective(*values).backward()
            nn.utils.clip_grad_norm_(self.critics.parameters(),10.)
        self.q_opt.step()
        self.counts["critic_warm" if warm else "critic"]+=1
        if warm:self.update_targets()

    def actor_step(self,batch):
        self.critics.requires_grad_(False)
        def objective(s,low,b):
            return -self.critics[0](torch.cat((s,low,self.actor.compose(s,b)),1)).mean()
        values=(batch["state"],batch["low_features150"],batch["base"])
        if not self.backward_graph.run("mm05-Actor",self.actor.parameters(),values,objective):
            self.a_opt.zero_grad(set_to_none=True);objective(*values).backward()
            nn.utils.clip_grad_norm_(self.actor.parameters(),10.)
        self.a_opt.step();self.critics.requires_grad_(True);self.update_targets();self.counts["actor_td3"]+=1


def audit():
    records={}
    for path in sorted((PREV/"D/main/M-RL").glob("seed*/block*/episodes/*/episode/substeps.npy")):
        sub=np.load(path,mmap_mode="r")
        last=int(sub[-1])
        if last not in (1,5,9,10) or str(last) in records:continue
        f=path.parent;meta=read(f/"metadata.json")
        if not meta["failure"] or np.load(f/"execution_source.npy")[-1]:continue
        t=np.load(f/"t.npy");dt=float(t[-1]-t[-2]); assert abs(dt-.002*last)<1.e-8
        mask=bool(np.load(f/"valid_transition.npy")[-1]); reason=meta["failure"]
        goal=meta["target_deg"]; cfg=meta["physical_config"];p=np.load(f/"qpos.npy");v=np.load(f/"qvel.npy")
        obj=np.load(f/"object_state.npy");phase=np.load(f/"judge_phase.npy");force=np.load(f/"contact.npy")
        st=np.asarray(cfg["base_xyz_m"][:2]);park=st-cfg["travel_m"]*np.array([np.cos(cfg["base_yaw_rad"]),np.sin(cfg["base_yaw_rad"])])
        def boundary(k,fail,step):
            return dict(steps=step,phase=int(phase[-1]),xy=p[k,:2],station=st,parking=park,velocity=v[k,:3],
                object=obj[k],force=force[k],failure=fail)
        components=terms(boundary(-2,None,0),boundary(-1,reason,last),np.load(f/"action_clipped.npy")[-1],goal)
        target=sum(components.values())
        loss=float(F.smooth_l1_loss(torch.tensor(0.,dtype=torch.float64),torch.tensor(target,dtype=torch.float64)))
        records[str(last)]=dict(path=str(f),raw_dt=dt,old_valid=mask,retained=True,reason=reason,terminated=True,
            discount=masks(last,True,False)[0],reward_terms=components,Q_target=target,
            huber_at_fixed_Q_zero=loss,training_buffer_import=False,raw_Q9_request_in_MM04="unrecorded")
        if len(records)==4:break
    if len(records)!=4:raise ValueError(("missing original terminals",list(records)))
    x=gae([1,2],[.5,1],[5,3],[5,10],[False,True],[True,False])
    if not np.allclose(x,[.5+GAMMA**.5*5,1]):raise AssertionError(x)
    write(ROOT/"A/terminal-check.json",dict(originals=records,external_truncation_bootstrap=GAMMA**.5,
        separate_episode_gae=x,example_new_validity="1..10 inclusive",old_engineering_Q_rows_imported=0,physics_substeps=0))


if __name__=="__main__":audit()
