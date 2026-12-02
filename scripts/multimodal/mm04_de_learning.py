"""MM04 high-level bounded residuals and twin delayed Q learning, in normalized H9 coordinates."""
from collections import deque
from copy import deepcopy
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scripts.multimodal.mm04_update_graph import FixedBackward

SCALE = np.array([.07,.08,*([1.]*7)],np.float32)
GAMMA = .99

def net(inputs, outputs):
    return nn.Sequential(nn.Linear(inputs,256),nn.LayerNorm(256),nn.SiLU(),
                         nn.Linear(256,256),nn.LayerNorm(256),nn.SiLU(),nn.Linear(256,outputs))

class Residual(nn.Module):
    def __init__(self,dim):
        super().__init__()
        self.body=net(dim,9)
        self.yaw_limit=1.25 if dim==96 else 1.
        nn.init.zeros_(self.body[-1].weight)
        nn.init.zeros_(self.body[-1].bias)

    def forward(self,state):
        return .25*torch.tanh(self.body(state))

    def compose(self,state,base,noise=0.):
        command=base+(self(state)+noise).clamp(-.25,.25)
        return torch.cat((command[:,:1].clamp(-1,1),command[:,1:2].clamp(-self.yaw_limit,self.yaw_limit),
                          command[:,2:].clamp(-1,1)),1)

class Learner:
    def __init__(self,dim,device):
        self.actor=Residual(dim).to(device)
        self.critics=nn.ModuleList([net(dim+9,1),net(dim+9,1)]).to(device)
        self.a_opt=torch.optim.Adam(self.actor.parameters(),lr=.0001)
        self.q_opt=torch.optim.Adam(self.critics.parameters(),lr=.0003)
        self.a_target=deepcopy(self.actor).requires_grad_(False)
        self.q_target=deepcopy(self.critics).requires_grad_(False)
        self.backward_graph=FixedBackward()
        self.counts=dict(critic_warm=0,critic=0,actor_td3=0,bc=0,model_joint=0)

    def pack(self):
        return {k:getattr(self,k).state_dict() for k in ('actor','critics','a_opt','q_opt','a_target','q_target')} | {"counts":self.counts.copy()}

    def load(self,p):
        self.backward_graph=FixedBackward()
        for k,v in p.items():
            if k=="counts": self.counts=v.copy()
            else: getattr(self,k).load_state_dict(v)

    def critic_step(self,batch,warm=False):
        # Draw once outside capture, matching the eager generator position and exact noise.
        noise=torch.randn_like(batch["act"])
        values=(batch["state"],batch["act"],batch["next"],batch["next_base"],batch["reward"],batch["discount"],noise)
        def objective(state,act,next_state,next_base,reward,discount,n):
            with torch.no_grad():
                a=self.a_target.compose(next_state,next_base,(n*.05).clamp(-.10,.10))
                z=torch.cat((next_state,a),1)
                target=reward+discount*torch.minimum(*(q(z)[:,0] for q in self.q_target))
            z=torch.cat((state,act),1)
            return sum(F.smooth_l1_loss(q(z)[:,0],target) for q in self.critics)

        if not self.backward_graph.run("critic",self.critics.parameters(),values,objective):
            self.q_opt.zero_grad(set_to_none=True)
            objective(*values).backward()
            nn.utils.clip_grad_norm_(self.critics.parameters(),10.)
        self.q_opt.step()
        self.counts["critic_warm" if warm else "critic"]+=1
        if warm: self.update_targets()

    def update_targets(self):
        with torch.no_grad():
            for src,dst in ((self.critics,self.q_target),(self.actor,self.a_target)):
                if self.backward_graph.enabled and next(src.parameters()).is_cuda:
                    torch._foreach_lerp_(list(dst.parameters()),list(src.parameters()),.005)
                else:
                    for p,t in zip(src.parameters(),dst.parameters(),strict=True):t.lerp_(p,.005)

    def actor_step(self,batch):
        self.critics.requires_grad_(False)
        def objective(state,base):
            q=self.critics[0](torch.cat((state,self.actor.compose(state,base)),1))
            return -q.mean()

        values=(batch["state"],batch["base"])
        if not self.backward_graph.run("actor",self.actor.parameters(),values,objective):
            self.a_opt.zero_grad(set_to_none=True)
            objective(*values).backward()
            nn.utils.clip_grad_norm_(self.actor.parameters(),10.)
        self.a_opt.step()
        self.critics.requires_grad_(True)
        self.update_targets()
        self.counts["actor_td3"]+=1

    def bc_step(self,s,b,label,model_term=None):
        def objective(state,base,target):
            return F.smooth_l1_loss(self.actor.compose(state,base),target,beta=.05)
        if model_term is None and self.backward_graph.run("bc",self.actor.parameters(),(s,b,label),objective):
            self.a_opt.step()
            self.counts["bc"]+=1
            return {}
        loss=objective(s,b,label)
        metrics={}
        params=list(self.actor.parameters())
        if model_term is not None:
            supervised=torch.cat([g.flatten() for g in torch.autograd.grad(loss,params,retain_graph=True)])
            modeled=torch.cat([g.flatten() for g in torch.autograd.grad(model_term,params,retain_graph=True)])
            before=torch.cat([p.detach().flatten() for p in params]).clone()
            metrics.update(bc=float(loss.detach()),model_term=float(model_term.detach()),
                grad_bc=float(supervised.norm()),grad_model=float(modeled.norm()),
                gradient_cosine=float(F.cosine_similarity(supervised,modeled,dim=0)))
            loss=loss+model_term
            self.counts["model_joint"]+=1
        self.a_opt.zero_grad(set_to_none=True)
        loss.backward()
        norm=nn.utils.clip_grad_norm_(params,10.)
        self.a_opt.step()
        if model_term is not None:
            delta=torch.cat([p.detach().flatten() for p in params])-before
            metrics.update(preclip=float(norm),postclip=min(10.,float(norm)),actual_adam_delta_l2=float(delta.norm()))
        self.counts["bc"]+=1
        return metrics

def potential(phase,xy,station,parking,velocity,obj,goal):
    if phase in (0,1,8,9,10,11):
        e=np.linalg.norm(xy-(parking if phase>=10 else station))/.20
        if phase in (1,8,9,11): e+=min(1.,np.linalg.norm(velocity[:2])/.10)
    elif phase in (2,3,7):
        dist=np.linalg.norm(obj[2:])
        e=(max(0,.10-dist) if phase==7 else dist)/.15
    else: e=abs(obj[0]-np.deg2rad(goal))/.50
    return -float(np.tanh(e))

def payoff(a,b,action,goal):
    phase=a["phase"]
    def phi(o): return potential(phase,o["xy"],o["station"],o["parking"],o["velocity"],o["object"],goal)
    r=2.*(b["phase"]-phase)+.2*(phi(b)-phi(a))
    duration=(b["time"]-a["time"])/.02 if "time" in a and "time" in b else 1.
    r-=duration*.002*float(np.maximum(np.asarray(b["force"])-20.,0).sum()/20)
    r-=duration*.002*np.mean(np.abs(action)>=.999)
    if b["failure"]: r-=1.+float("support" in str(b["failure"]) or "contact" in str(b["failure"]))
    return r

class Frozen:
    def __init__(self,parent,low,device):
        self.device=device
        if low:
            from scripts.multimodal.mm04_c import OnlineBelief
            from scripts.multimodal.mm04_b import HomeLow
            self.belief=OnlineBelief.load(parent,device=device)
            self.low=HomeLow.load(low,device=device).eval().requires_grad_(False)
            self.dim=96
        else:
            from learning.multimodal.mm03_task import load_task_actor
            self.old,self.vocab,_=load_task_actor(parent,device)
            self.old.requires_grad_(False)
            self.low=self.old.low
            self.belief=None
            self.dim=48+32+96+75+9

    def tensor(self,x):
        return torch.as_tensor(np.asarray(x).copy(),device=self.device)[None]

    @torch.no_grad()
    def reset(self,text):
        self.hist=deque(maxlen=10)
        self.acts=deque(maxlen=10)
        if self.belief: self.belief.reset(text)
        else: self.text=self.old.encode_text(self.tensor(self.vocab.encode(text)))

    @torch.no_grad()
    def feature(self,obs):
        self.hist.extend([obs["p"]]*(1 if self.hist else 10))
        self.acts.extend([obs["prev"]]*(1 if self.acts else 10))
        self.h,self.a=self.tensor(self.hist),self.tensor(self.acts)
        if self.belief:
            f,high=self.belief.step(obs["p"],obs["prev"],obs["image"],obs["time"],obs["image_t"])
            return np.asarray(f,np.float32).reshape(-1),np.asarray(high,np.float32).reshape(9)/SCALE
        if obs["image"] is not None: self.visual=self.old.encode_visual(*(self.tensor(x) for x in obs["image"]))
        timing=self.tensor(np.float32([obs["time"]-obs["image_t"],1.,obs["time"]]))
        high,_=self.old.high_features(self.visual,self.text,self.h,self.a,timing)
        h=((self.h-self.old.proprio_mean)/self.old.proprio_std).clamp(-10,10)
        a=((self.a-self.old.action_mean)/self.old.action_std).clamp(-10,10)
        seq=torch.cat((h,a),-1)
        base=high/self.tensor(SCALE)
        state=torch.cat((self.visual,self.text,self.old.history_model(seq.flatten(1)),seq[:,-1],base),1)
        return state[0].cpu().numpy(),base[0].cpu().numpy()

    @torch.no_grad()
    def action(self,combined):
        hi=self.tensor(combined*SCALE)
        return torch.cat((self.low(self.h,self.a,hi[:,:2]),hi[:,2:]),1).clamp(-1,1)[0].cpu().numpy()

def transitions(rows):
    """Every successor belongs to its episode. Truncation retains its legitimate bootstrap."""
    keys=("state","base","act","reward","discount","next","next_base","label","valid")
    out={k:[] for k in keys}
    for i,row in enumerate(rows):
        cumulative=0.
        discount=1.
        end=row
        for nxt in rows[i:i+3]:
            if nxt["source"]!=row["source"] or nxt.get("episode_id")!=row.get("episode_id"):break
            n=nxt.get("substeps",10 if nxt.get("complete") else None)
            terminal=nxt.get("terminated",nxt.get("terminal",False))
            if n is None and not terminal:raise ValueError("Missing duration of a nonterminal partial transition")
            if n is not None and not 1<=int(n)<=10:raise ValueError(("substeps",n))
            cumulative+=discount*nxt["r"]
            end=nxt
            if terminal:
                discount=0.
                break
            discount*=GAMMA**(n/10.)
            if nxt.get("truncated",False):break
        data=(row["s"],row["b"],row["act"],cumulative,discount,end["s1"],end["b1"],row["label"],row["valid"])
        for k,x in zip(keys,data,strict=True): out[k].append(x)
    return {k:np.asarray(v,np.float32) for k,v in out.items()}

def samples(bank,ids,device):
    return {k:torch.as_tensor(v[ids],device=device) for k,v in bank.items()}

def stack(banks):
    banks=[b for b in banks if len(b["state"])]
    return {k:np.concatenate([b[k] for b in banks]) for k in banks[0]}
