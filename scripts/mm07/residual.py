"""Conditional same-parent native residual TD3 and independently qualified contact model."""
from pathlib import Path
import os
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scripts.mm07 import budget
from scripts.mm07.common import ROOT,REG,FAMILY_SCALE,draw,now,digest,read,write,signature
from scripts.mm07.native import raw_feature
from scripts.mm07.policy import load_actor
from scripts.mm07.sensors import Navigation
from scripts.mm07.train import persist,cpu_copy
from scripts.multimodal.obs_native import World
from scripts.multimodal.mm05_native import write_snapshot
from scripts.mm07.snapshots import read_state
from scripts.multimodal.obs_actor import language

def mlp(n,m):return nn.Sequential(nn.Linear(n,192),nn.LayerNorm(192),nn.SiLU(),nn.Linear(192,128),nn.SiLU(),nn.Linear(128,m))
def bounded(actor,x):
    return (x[...,128:]+.2*actor(x).tanh()).clamp(-1,1)
def physical(w):
    d=w.d;R=d.xmat[w.m.body("m1_base_link").id].reshape(3,3)
    return np.array([*d.qpos[:3],np.arctan2(R[1,0],R[0,0]),*d.site_xpos[w.j.tcp],w.j.last.get("net_door_n",0.)],"f")
def reward(w,old):
    j=w.j;dist=j.last["station_error_m"];tcp=j.last["tcp_handle_m"]
    return float(2*(j.i-old[0])+4*(old[1]-dist)+2*(old[2]-tcp)-.002*dist-.0002*j.last["heading_error_deg"]-.001*max(0.,j.last["net_door_n"]-5.)+5*j.passed-2*bool(j.failure))

def episode(root,idx,parent,sensor,actor,policy,cap,save_states=False,reload=None,role="residual_rl_comparison"):
    dest=root/(f"ep-{idx:06}" if reload is None else "independent-reload");out=dest/"transitions.npz"
    if (dest/"result.json").exists() and out.exists():return read(dest/"result.json")
    dest.mkdir(parents=True,exist_ok=True)
    job=draw("train",1000000+idx) if reload is None else reload["draw"]
    job.update(method="frozen-visual-plus-bounded-residual",role=role,size=128)
    spec=dict(id=f"residual/{root.name}/{idx}",controller="residual",vision=sensor)
    world=World(ROOT,job);nav=Navigation(world,spec);base,pm=load_actor(parent);h=None;last=None;t=language(job["side"],job["goal"])
    tx=budget.begin(str(dest),role);n=sub=room=0;partial=False;buff=[];saved=False
    def observe(o):
        nonlocal h,last
        nav.estimate(o);x=raw_feature(o,t,last);x[85:]=nav.feature25;last=o["time"]
        with torch.no_grad():
            v=torch.from_numpy(x)[None,None];state,h=base.recurrent(v,h);a=base.decode(state[:,0],v[:,0])[0,0].numpy()
        return np.r_[state[0,0].numpy(),a/FAMILY_SCALE].astype("f")
    try:
        o=world.observe();x=observe(o)
        while not o["done"] and world.tick<cap:
            if not room:room=budget.reserve(tx,min(128,cap-world.tick),n,sub);n=sub=0
            if not room:break
            z=physical(world);old=(world.j.i,float(np.linalg.norm(o["oracle"][:2])),float(np.linalg.norm(o["oracle"][11:14])))
            with torch.no_grad():a=bounded(actor,torch.from_numpy(x)[None]).numpy()[0]
            if save_states and not saved and 3<=world.j.i<=5 and world.tick%13==idx%13:
                write_snapshot(dest/"pair-state.pkl.zst",dict(snapshot_abi="mm07-precision-v1",native=world.snapshot(),feature=x,physical=z,action=a,draw=job))
                saved=True
            label=o["expert"].copy()/FAMILY_SCALE;valid=o["high9_valid"];start=world.j.steps;partial=True
            o=world.step(a*FAMILY_SCALE,source="student");partial=False;room-=1;n+=1;sub+=world.j.steps-start
            y=observe(o);buff.append((x,a,y,reward(world,old),float(o["done"]),label,float(valid),z,physical(world),float(world.j.last["both"])))
            x=y
        raw=world.finish(dest/"capture",truncated=not o["done"]);ep=dest/"capture/episode";ep.rename(dest/"episode")
        keys=("x","a","nx","r","end","teacher","valid","z","nz","touch")
        store={k:np.stack(v).astype("f") for k,v in zip(keys,zip(*buff))};np.savez(out,**store)
        r=raw|dict(id=str(dest),controller="residual",origin="frame0",actor_sha=digest(policy),policy=str(policy),parent=parent,sensor=sensor,
          frozen_policy_for_entire_episode=True,formal_frame0=True,frame0_full=bool(raw["success"] and raw["ordered_event_count"]==12),inherited_events=0,
          suffix_events=raw["ordered_event_count"],source_revision=os.environ["MM07_REV"],split=job["split"],draw=job,at=now())
        write(dest/"result.json",r);budget.close(tx,n,sub,"done",str(out),True);tx=None
        return r
    except BaseException as exc:
        if tx is not None:budget.close(tx,n,sub,"failed",repr(exc),False,int(partial))
        raise
    finally:world.close()

class ContactModel(nn.Module):
    def __init__(self):
        super().__init__();self.nets=nn.ModuleDict({str(h):mlp(137+8+9*h,10) for h in (1,8,32)})
    def forward(self,x,z,actions):
        raw=self.nets[str(actions.shape[1])](torch.cat((x,z,actions.flatten(1)),-1))
        return torch.cat((z+raw[:,:8],raw[:,8:]),1)

def model_qualification(root,episodes,net):
    # Hold out whole parent episodes; measurements for scoring and candidate rankings are disjoint from fits.
    episode_paths=[root/f"ep-{i:06}/transitions.npz" for i in range(episodes)]
    data=[]
    for p in episode_paths:
        with np.load(p) as f:data.append({k:f[k] for k in ("x","a","z","nz","touch","r")})
    fit=[a for i,a in enumerate(data) if i%5];test=[a for i,a in enumerate(data) if i%5==0]
    rng=np.random.default_rng(1733);opt=torch.optim.Adam(net.parameters(),3e-4)
    def batch(selected,h,contact=False):
        rows=[]
        for _ in range(64):
            ep=selected[int(rng.integers(len(selected)))];idx=np.arange(max(0,len(ep["x"])-h))
            if contact:idx=idx[np.convolve(ep["touch"],np.ones(h),"valid")[:len(idx)]>0]
            if not len(idx):continue
            i=int(rng.choice(idx));rows.append((ep["x"][i],ep["z"][i],ep["a"][i:i+h],ep["nz"][i+h-1],ep["touch"][i+h-1],ep["r"][i:i+h].sum()))
        if not rows:return None
        return [torch.tensor(np.stack(x),dtype=torch.float32) for x in zip(*rows)]
    tx=budget.begin(str(root/"world-fit"),"world_model");updates=0
    try:
        for u in range(4096):
            h=(1,8,32)[u%3];b=batch(fit,h)
            if b is None:break
            x,z,a,truth,label,reward_sum=b;p=net(x,z,a)
            loss=F.smooth_l1_loss(p[:,:8],truth)+F.binary_cross_entropy_with_logits(p[:,8],label)+F.smooth_l1_loss(p[:,9],reward_sum)
            if not budget.reserve(tx,1,1 if updates else 0):break
            opt.zero_grad();loss.backward();opt.step();updates+=1
        budget.close(tx,1 if updates else 0,0,"done","conditional physical model",True)
    except BaseException as e:budget.close(tx,0,0,"failed",repr(e),False);raise
    measures={};qual=False
    with torch.no_grad():
        for h in (1,8,32):
            errors=[];preds=[];labels=[]
            for _ in range(12):
                b=batch(test,h,True)
                if b is None:continue
                x,z,a,y,t,_=b;v=net(x,z,a);err=v[:,:8]-y
                errors.extend(torch.stack((err[:,:3].norm(dim=1),torch.rad2deg(torch.atan2(err[:,3].sin(),err[:,3].cos()).abs()),err[:,4:7].norm(dim=1),err[:,7].abs()),1).numpy())
                preds.extend((v[:,8]>0).numpy());labels.extend((t>.5).numpy())
            if not errors:measures[h]=dict(n=0,passed=False);continue
            p=np.array(preds);t=np.array(labels);q=np.quantile(errors,.95,axis=0);precision=np.sum(p&t)/max(1,sum(p));recall=np.sum(p&t)/max(1,sum(t))
            lim=np.array([.002,.2,.003,.5]) if h==8 else np.array([.005,.5,.005,.75])
            measures[h]=dict(n=len(errors),p95=q,precision=precision,recall=recall,passed=bool(np.all(q<=lim) and min(precision,recall)>=.9))
    ranking=[];tie=.001
    if measures[8]["passed"]:
        # Rank non-tied paid, native alternatives at distinct saved states.
        for i in range(episodes):
            state=root/f"ep-{i:06}/pair-state.pkl.zst"
            if not state.exists():continue
            v=read_state(state);scores=[]
            for sign in (-1,1):
                w=World(ROOT,v["draw"]);o=w.restore(v["native"],True);a=np.clip(v["action"]+sign*.025,-1,1).astype("f")
                tx=budget.begin(str(state)+str(sign),"evaluation_and_engineering");paid=budget.reserve(tx,8);n=sub=0;rs=0
                try:
                    for k in range(min(8,paid)):
                        if o["done"]:break
                        old=(w.j.i,np.linalg.norm(o["oracle"][:2]),np.linalg.norm(o["oracle"][11:14]));start=w.j.steps
                        o=w.step(a*FAMILY_SCALE,source="student");rs+=reward(w,old);n+=1;sub+=w.j.steps-start
                    with torch.no_grad():prediction=float(net(torch.tensor(v["feature"])[None],torch.tensor(v["physical"])[None],torch.tensor(a).repeat(1,8,1))[0,9])
                    scores.append([rs,prediction]);budget.close(tx,n,sub,"done","paired counterfactual",True)
                finally:w.close()
            ranking.append(np.diff(scores,axis=0)[0])
    usable=[r for r in ranking if abs(r[0])>tie and abs(r[1])>tie]
    qual=bool(measures[8]["passed"] and len(usable)>=64 and np.mean([r[0]*r[1]>0 for r in usable])>=.8)
    result=dict(horizons=measures,independent_n=len(ranking),non_ties=len(usable),reward_tie_margin=tie,H8_admitted=qual,H32_admitted=False,
         updates=updates,training_episodes=len(fit),heldout_episodes=len(test))
    write(root/"model-qualification.json",result);persist(root/"contact-model.pt",cpu_copy(net.state_dict()));return qual

def run(variant,seed,arm,parent,sensor):
    import copy
    seed=int(seed);p=Path(parent);folder=ROOT/f"residual/{variant}/{seed}/{arm}";folder.mkdir(parents=True,exist_ok=True)
    if not (ROOT/"gates"/("confirmed-visual-"+variant+".json")).exists():raise ValueError("Unadmitted residual comparison")
    torch.set_num_threads(1);torch.manual_seed(seed);rng=np.random.default_rng(seed)
    actor=mlp(137,9);nn.init.zeros_(actor[-1].weight);nn.init.zeros_(actor[-1].bias)
    q1,q2=mlp(146,1),mlp(146,1);ta,tq1,tq2=[copy.deepcopy(v).requires_grad_(False) for v in (actor,q1,q2)]
    ao=torch.optim.Adam(actor.parameters(),2e-4);qo=torch.optim.Adam(list(q1.parameters())+list(q2.parameters()),3e-4)
    nets=[actor,q1,q2,ta,tq1,tq2];model=ContactModel();approved=False
    u=qa=aa=i=0;replay=[];resume=folder/"durable.pt"
    if resume.exists():
        c=torch.load(resume,map_location="cpu",weights_only=False);assert c["parent"]==digest(p) and c["sensor"]==digest(sensor)
        for m,s in zip(nets,c["nets"]):m.load_state_dict(s)
        qo.load_state_dict(c["qo"]);ao.load_state_dict(c["ao"]);rng.bit_generator.state=c["rng"];torch.set_rng_state(c["torch"])
        i,qa,aa,u=c["counts"];approved=c["wm"]
        if approved:model.load_state_dict(torch.load(folder/"contact-model.pt",weights_only=True))
        for j in range(max(0,i-32),i):
            with np.load(folder/f"ep-{j:06}/transitions.npz") as f:replay.append(dict(f))
    def checkpoint():persist(resume,cpu_copy(dict(parent=digest(p),sensor=digest(sensor),nets=[m.state_dict() for m in nets],qo=qo.state_dict(),ao=ao.state_dict(),
                                                       rng=rng.bit_generator.state,torch=torch.get_rng_state(),counts=[i,qa,aa,u],wm=approved)))
    cap=1048576
    while u<cap and not (ROOT/"STOP").exists():
        path=folder/f"policy-{i:06}.pt"
        if not path.exists():persist(path,dict(abi="mm07-residual-v1",base=parent,sensor=sensor,residual=actor.state_dict(),actor_updates=aa))
        r=episode(folder,i,parent,sensor,actor,path,min(10000,cap-u),save_states=i<96 and arm=="R-WM")
        if r["frame0_full"]:
            from scripts.mm07.evidence import render
            first=ROOT/"first"/("residual-"+arm+str(seed));first.mkdir(parents=True,exist_ok=True)
            source=folder/f"ep-{i:06}/result.json"
            if not (first/"source.json").exists():
                render(source,ROOT/"videos"/f"residual-{arm}-{seed}-first.mp4",arm+" first frame0")
                # Independent construction, serialization and reload of the frozen residual.
                replica=mlp(137,9);replica.load_state_dict(torch.load(path,map_location="cpu",weights_only=False)["residual"])
                rr=episode(first,i,parent,sensor,replica,path,10000,reload=r,role="evaluation_and_engineering")
                write(first/"independent.json",dict(original=str(source),reload=rr,policy_sha=digest(path)))
                write(first/"verified-source.json",dict(source=str(source),same_events=rr["events"]==r["events"],success=rr["frame0_full"]))
        with np.load(folder/f"ep-{i:06}/transitions.npz") as f:replay.append(dict(f))
        if len(replay)>32:replay.pop(0)
        u+=r["paid_decisions"];i+=1
        if i==96 and arm=="R-WM":
            approved=model_qualification(folder,i,model)
            if not approved:
                checkpoint();write(folder/"complete.json",dict(status="model term rejected at registered native gate",paid_decisions=u,critic_updates=qa,actor_updates=aa,full=None));return
        if i>=96:
            for _ in range(min(u//4-qa,r["paid_decisions"]//4)):
                block=replay[int(rng.integers(len(replay)))];ix=rng.integers(len(block["r"]),size=128)
                x,a,nx,rew,end,teacher,valid,z=[torch.tensor(block[k][ix]) for k in ("x","a","nx","r","end","teacher","valid","z")]
                with torch.no_grad():
                    nxt=(bounded(ta,nx)+(.04*torch.randn_like(a)).clamp(-.08,.08)).clamp(-1,1)
                    c=torch.cat((nx,nxt),1);target=rew+.99*(1-end)*torch.minimum(tq1(c)[:,0],tq2(c)[:,0])
                v=torch.cat((x,a),1);loss=F.mse_loss(q1(v)[:,0],target)+F.mse_loss(q2(v)[:,0],target)
                qo.zero_grad();loss.backward();qo.step();qa+=1
                if qa%2==0:
                    pred=bounded(actor,x);bc=(F.smooth_l1_loss(pred,teacher,reduction="none").mean(1)*valid).sum()/valid.sum().clamp(min=1)
                    l=-q1(torch.cat((x,pred),1)).mean()+2*bc
                    if approved:l-=.02*model(x,z,pred[:,None,:].expand(-1,8,-1))[:,9].mean()
                    ao.zero_grad();l.backward();ao.step();aa+=1
                    for m,tgt in zip(nets[:3],nets[3:]):
                        for v,w in zip(m.parameters(),tgt.parameters()):w.data.lerp_(v.data,.005)
        checkpoint();write(folder/"progress.json",dict(at=now(),decisions=u,critic_updates=qa,actor_updates=aa,model_term=approved,parent_sha=digest(p)))
    if u>=cap:write(folder/"complete.json",dict(status="initial registered arm budget",decisions=u,critic_updates=qa,actor_updates=aa,world_model=approved))
if __name__=="__main__":
    import sys
    run(*sys.argv[1:])
