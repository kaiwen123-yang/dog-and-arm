"""Current-student contact dynamics, true recovery targets and bounded H8 direction trials."""
from copy import deepcopy
from pathlib import Path
import sys
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from scripts.multimodal.mm03_a_train import save
from scripts.multimodal.mm04_de import instruction
from scripts.multimodal.mm04_de_learning import net,Residual
from scripts.multimodal.mm05_common import *
from scripts.multimodal.mm05_cases import Pool,Group,package,evaluate,conditions,score
from scripts.multimodal.mm05_q import row
from scripts.multimodal.mm05_rollout import prefix,act

TARGETS={"no_contact":64,"first_contact":64,"bilateral_loaded":64,"support_loss":32,"release_retreat":32}
PRIV=np.array([50.]*8+[.02]*4+[10.]*2+[.5,1.,.3,.3,.3],np.float32)


def modes(a,b):
    if np.any(b["unloaded_s"]>0):yield "support_loss"
    if np.any(b["force"]>.01) and not np.any(a["force"]>.01):yield "first_contact"
    if b["bilateral_substeps"]:yield "bilateral_loaded"
    if 7<=a["phase"]<=11:yield "release_retreat"
    if not np.any(b["force"]>.01) and not np.any(b["unloaded_s"]):yield "no_contact"


def probes(seed,ident):
    from scripts.multimodal.mm05_native import read_snapshot,write_snapshot
    dest=ROOT/f"E/{seed}/probes";folder=dest;dest.mkdir(parents=True,exist_ok=True)
    bank=read(ROOT/"D/bank/ready.json")["points"]
    bank=sorted(bank,key=lambda p:(p["tick"]%25,p["phase_group"],p["scene"],p["side"],p["goal"]))
    g=Group(ident);per={k:0 for k in TARGETS};anchors=[];physics=recovery=0
    with Pool(3) as pool:
        for start in range(0,256,3):
            ids=list(range(start,min(256,start+3)));pending=[];jobs={};obs={};rows={};feat={};selected={}
            for k,i in enumerate(ids):
                path=dest/f"{i:03d}"
                if (path/"receipt.json").exists():
                    rec=read(path/"receipt.json");physics+=rec["substeps"];recovery+=rec["recovery_substeps"]
                    for a in rec["anchors"]:anchors.append(a);per[a["mode"]]+=1
                    continue
                point=bank[(i*37+(seed-1701)*11)%len(bank)]
                tasks=dict(id=f"probe-{seed}-{i}",method="E-current-student",role="probe",origin="restored_teacher_start",
                    scene=point["scene"],side=point["side"],goal=point["goal"],prefix_ticks=point["tick"])
                g.reset({k:instruction(point["side"],point["goal"])});prefix(g,k,point)
                obs[k]=pool.rpc({k:("reset",tasks,point["path"])})[k];feat[k]=g.observe({k:obs[k]})[k]
                jobs[k]=(point,path,tasks);rows[k]=[];selected[k]=[]
            for tick in range(32):
                if not obs:break
                # Save pre-action boundary only if chosen after observing the actual solved mode.
                # A full causal prefix is already archived in the referenced teacher episode.
                pre={k:str(jobs[k][1]/f"boundary{tick:02d}.pkl") for k in obs}
                pool.rpc({k:("capture",p) for k,p in pre.items()})
                mem=g.capture()
                after=pool.rpc({k:("step",feat[k]["action"]) for k in obs})
                nxt=g.observe(after)
                for k,o in list(obs.items()):
                    pt,path,job=jobs[k];b=after[k];f=feat[k]
                    r=row(ident,job["id"],"student",f,nxt[k],o,b,job["goal"],tick==31 and not b["done"])
                    valid=list(modes(o,b));r["mode"]="|".join(valid) or "other";rows[k].append(r)
                    # Select one unique student boundary per probe, preferring unfilled rare modes.
                    for md in valid:
                        if selected[k] or per[md]>=TARGETS[md] or (md=="no_contact" and tick<3):continue
                        state={key:(v[:,k:k+1].clone() if key in ("hidden","aug_hidden") else v[k:k+1].clone()
                                    if torch.is_tensor(v) else v[k:k+1].copy()) for key,v in mem.items()}
                        feat_path=path/"policy.pt";save(feat_path,dict(state=state,feature=f,obs=o))
                        anchor=dict(mode=md,native=pre[k],policy=str(feat_path),scene=job["scene"],side=job["side"],goal=job["goal"],
                            trajectory=job["id"],parent=str(pt["path"]),tick=tick)
                        selected[k].append(anchor);anchors.append(anchor);per[md]+=1;break
                    if b["done"] or tick==31:del obs[k]
                    else:obs[k]=b;feat[k]=nxt[k]
            for k,rr in rows.items():
                pt,path,job=jobs[k];p=path/"rows.npz";path.mkdir(exist_ok=True,parents=True)
                with p.open("wb") as f:np.savez_compressed(f,**{s:np.array([r[s] for r in rr]) for s in rr[0] if s not in ("actuation_low_sha","source")})
                paid=sum(r["substeps"] for r in rr);physics+=paid;recsteps=0
                for a in selected[k]:
                    src=read_snapshot(a["native"]);src["job"]=dict(src["job"],role="teacher")
                    src.pop("writer_parent",None)
                    # Recovery uses the actual pre-action controller and solver boundary.
                    tmp=path/"teacher-start.pkl";write_snapshot(tmp,src)
                    o=pool.rpc({k:("resume",str(tmp))})[k];start_steps=o["steps"];ys=[]
                    for t in range(32):
                        if o["done"]:break
                        o=pool.rpc({k:("step",None)})[k]
                        ys.append(np.r_[o["wheels"],o["wheel_min"],o["unloaded_s"],o["force"],o["object"],o["done"]])
                    np.save(path/"teacher-recovery.npy",np.array(ys));recsteps=o["steps"]-start_steps
                    tmp.unlink()
                recovery+=recsteps
                write(path/"receipt.json",dict(anchors=selected[k],scene=job["scene"],trajectory=job["id"],substeps=paid,recovery_substeps=recsteps))
                # The chosen boundary depends on its earlier deltas. Later unused snapshots can be retired.
                last=selected[k][0]["tick"] if selected[k] else -1
                for q in path.glob("boundary*.pkl"):
                    if int(q.stem[8:])>last:q.unlink()
    write(dest/"index.json",dict(anchors=anchors,coverage=per,substeps=physics,teacher_recovery_substeps=recovery))
    return dest


class Dynamics(nn.Module):
    def __init__(self,dim):
        super().__init__();self.dim=dim
        self.body=net(dim+9+9,dim+9+19+2)
        self.bridge=nn.Sequential(nn.Linear(dim,96),nn.SiLU(),nn.Linear(96,dim))
        nn.init.zeros_(self.bridge[-1].weight);nn.init.zeros_(self.bridge[-1].bias)
    def forward(self,s,b,a):
        ds,db,priv,r,keep=self.body(torch.cat((s,b,a),1)).split((self.dim,9,19,1,1),1)
        return s+ds+self.bridge(ds),b+db,priv,r[:,0],keep[:,0]


class OnlineModel:
    def __init__(self,seed):
        cp=torch.load(ROOT/f"E/{seed}/model.pt",map_location="cuda",weights_only=False)
        self.model=Dynamics(cp["dim"]).cuda();self.model.load_state_dict(cp["model"]);self.model.eval().requires_grad_(False)
        self.ident=cp["identity"]
    def returns(self,actor,s,b,delta=None):
        total=s.new_zeros(len(s));credit=torch.ones_like(total)
        for t in range(8):
            a=actor.compose(s,b,delta if t==0 and delta is not None else 0.)
            s,b,priv,r,keep=self.model(s,b,a)
            total=total+credit*r;credit=credit*.99*keep.sigmoid()
        return total
    def actor_term(self,learner,s,b):return -.05*self.returns(learner.actor,s,b).mean()


def fit_one(seed,ident):
    dest=ROOT/f"E/{seed}";index=dest/"probes/index.json"
    if not index.exists():probes(seed,ident)
    table={};split=[];modes_all=[]
    for p in sorted((dest/"probes").glob("*/rows.npz")):
        rec=read(p.parent/"receipt.json")
        with np.load(p) as ar:
            for k in ("state","base","act","next","next_base","next_priv","terminated","reward"):
                table.setdefault(k,[]).append(ar[k])
            split.extend([rec["scene"]=="tr_offset"]*len(ar["act"]));modes_all.extend(ar["mode"].tolist())
    values={k:torch.tensor(np.concatenate(v),device="cuda",dtype=torch.float32) for k,v in table.items()}
    values["next_priv"]/=torch.tensor(PRIV,device="cuda")
    mask=np.asarray(split);train=torch.as_tensor(np.flatnonzero(~mask),device="cuda")
    hold=torch.as_tensor(np.flatnonzero(mask),device="cuda")
    torch.manual_seed(seed);dim=values["state"].shape[1];model=Dynamics(dim).cuda()
    opt=torch.optim.AdamW(model.body.parameters(),lr=.0003);bridge=torch.optim.Adam(model.bridge.parameters(),lr=.0002)
    p=dest/"model.pt";n=0;rng=torch.Generator(device="cuda").manual_seed(seed)
    if p.exists():
        cp=torch.load(p,map_location="cuda",weights_only=False);model.load_state_dict(cp["model"]);opt.load_state_dict(cp["optimizer"]);bridge.load_state_dict(cp["bridge"])
        rng.set_state(cp["rng"].cpu());n=cp["updates"]
    def losses(ids):
        s,b,priv,r,cont=model(values["state"][ids],values["base"][ids],values["act"][ids])
        dyn=F.smooth_l1_loss(s,values["next"][ids])+F.smooth_l1_loss(b,values["next_base"][ids])
        term=1.-values["terminated"][ids]
        return dyn+F.smooth_l1_loss(priv,values["next_priv"][ids])+F.smooth_l1_loss(r,values["reward"][ids])+F.binary_cross_entropy_with_logits(cont,term),dyn
    for i in range(n+1,4601):
        ids=train[torch.randint(len(train),(256,),generator=rng,device="cuda")]
        loss,dyn=losses(ids);model.zero_grad(set_to_none=True)
        if i<=4000:loss.backward();opt.step()
        else:dyn.backward();bridge.step()
        if i%100==0 or i==1:save(p,dict(dim=dim,identity=ident,model=model.state_dict(),optimizer=opt.state_dict(),bridge=bridge.state_dict(),rng=rng.get_state(),updates=i))
    metrics={}
    with torch.no_grad():
        for md in (*TARGETS,"all"):
            chosen=[i for i in np.flatnonzero(mask) if md=="all" or md in modes_all[i].split("|")]
            if chosen:
                sel=torch.as_tensor(chosen,device="cuda");s,b,priv,r,c=model(values["state"][sel],values["base"][sel],values["act"][sel])
                metrics[md]=dict(rows=len(chosen),privileged_MAE=(priv-values["next_priv"][sel]).abs().mean(0).tolist(),
                    continue_Brier=float(((c.sigmoid()-(1-values["terminated"][sel]))**2).mean()),reward_MAE=float((r-values["reward"][sel]).abs().mean()))
            else:metrics[md]=dict(rows=0,estimate=None)
    write(dest/"fit.json",dict(WM_updates=4000,bridge_updates=600,train_rows=len(train),validation_rows=len(hold),
        validation_scene="tr_offset",validation=metrics,anchors=read(index)["coverage"],identity=ident))


def run(which):
    if which=="fit":
        ids=read(ROOT/"A/A0-initial-parent.json")["selected"]
        for s in SEEDS:fit_one(s,ids[str(s)])
        write(ROOT/"E/model-ready.json",dict(models={s:str(ROOT/f"E/{s}/model.pt") for s in SEEDS}))
    else:
        from scripts.multimodal.mm05_direction import screen
        screen()


if __name__=="__main__":run(sys.argv[1])
