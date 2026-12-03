"""Causal RGB-D station, heading and handle estimator on locked train and development histories."""
import argparse
import fcntl
import math
import os
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scripts.multimodal.mm05_common import read,write,digest,signature
from scripts.multimodal.obs_frames import render_cache
from scripts.multimodal.obs_native import draw
from scripts.multimodal.obs_look import smooth

TARGET=np.array([.20,.045,.11,.04,.50,.24,.19,1.,1.,1.],"f")
ABI="obs-wrist-spatial64-history80-relative10-v1"
def save(path,value):
    path=Path(path);path.parent.mkdir(exist_ok=True,parents=True);temp=path.with_name("."+path.name+f".{os.getpid()}")
    torch.save(value,temp);temp.replace(path)
def load(path):return torch.load(path,map_location="cpu",weights_only=False)
class Estimator(nn.Module):
    def __init__(self,size,mean=None,std=None):
        super().__init__();self.size=int(size)
        self.register_buffer("mean",torch.zeros(83) if mean is None else torch.as_tensor(mean,dtype=torch.float32))
        self.register_buffer("std",torch.ones(83) if std is None else torch.as_tensor(std,dtype=torch.float32))
        self.register_buffer("scale",torch.tensor(TARGET))
        self.stem=nn.Sequential(nn.Conv2d(7,24,5,2,2),nn.GroupNorm(4,24),nn.SiLU(),
            nn.Conv2d(24,32,3,2,1),nn.GroupNorm(4,32),nn.SiLU(),nn.Conv2d(32,48,3,2,1),nn.GroupNorm(6,48),nn.SiLU(),
            nn.AdaptiveAvgPool2d((5,5)),nn.Flatten(),nn.Linear(48*25,128),nn.LayerNorm(128),nn.SiLU(),nn.Linear(128,64))
        coord=torch.linspace(-1,1,size);v,u=torch.meshgrid(coord,coord,indexing="ij")
        self.register_buffer("grid",torch.stack((u,v)))
        self.join=nn.Sequential(nn.Linear(83+64,128),nn.LayerNorm(128),nn.SiLU());self.gru=nn.GRU(128,96,batch_first=True)
        self.head=nn.Sequential(nn.Linear(96,96),nn.SiLU(),nn.Linear(96,10))
        self.pixel=nn.Linear(96,3)
    def encode_image(self,rgb,depth,valid):
        if rgb.shape[1:3]!=(self.size,self.size):raise ValueError("Wrist resolution identity mismatch")
        mask=valid.bool()&torch.isfinite(depth)&(depth>0)
        z=torch.where(mask,depth,0.).clamp(0,5.).log1p()/math.log(6)
        x=torch.cat((rgb.permute(0,3,1,2).float()/255.-.5,z[:,None],mask[:,None].float(),self.grid.expand(len(rgb),-1,-1,-1)),1)
        return self.stem(x)
    def sequence(self,vision,legal,hidden=None):
        x=self.join(torch.cat((vision,((legal-self.mean)/self.std).clamp(-10,10)),-1))
        y,h=self.gru(x,hidden)
        return self.head(y)*self.scale,self.pixel(y),h
def load_encoder(path,device="cuda"):
    p=load(path)
    if p["abi"]!=ABI:raise ValueError("Sensor model version changed")
    model=Estimator(p["size"]);model.load_state_dict(p["model"])
    return model.to(device).eval()
def language(job):
    v=np.zeros(4,"f");v[(job["side"]=="push")*2+(job["goal"]==25)]=1.;return v
def episode(root,ep,size,alternate=None):
    ep=Path(ep);labels,raw=render_cache(root,ep,size,alternate)
    arr=lambda path,name:np.load(path/(name+".npy"),mmap_mode="r")
    m=read(ep/"metadata.json");job=m["draw"]
    with np.load(labels/"labels.npz") as cache:
        at=cache["rows"];idx=np.minimum(at,len(arr(ep,"oracle"))-1);axis=cache["axis"];view=cache["view"]
    legal=np.column_stack((arr(ep,"proprio")[at],arr(ep,"previous_action")[at],arr(ep,"executor")[idx],
                    np.broadcast_to(language(job),(len(at),4)))).astype("f")
    o=arr(ep,"oracle")[idx];target=np.column_stack((o[:,:4],o[:,6:9],axis)).astype("f")
    missing=at>=len(arr(ep,"oracle"))
    if job["split"]=="development" and np.any(missing):
        # Oracle arrays contain transitions, while a final camera exposure can
        # belong to the terminal boundary. Score it using the saved exact pose.
        import mujoco as mj
        from scripts.multimodal.obs_native import prepare_plant
        from scripts.multimodal.collect_feasibility import teacher_config
        cfg=teacher_config(job["side"],job["goal"])
        plant=prepare_plant(root,job["side"],job["goal"]);native=mj.MjData(plant)
        base=plant.body("m1_base_link").id;site=plant.site(cfg["handle_site"]).id
        poses=arr(ep,"qpos")
        for z in np.flatnonzero(missing):
            native.qpos[:]=poses[at[z]];mj.mj_kinematics(plant,native)
            rot=native.xmat[base].reshape(3,3);heading=cfg["base_yaw_rad"]-np.arctan2(rot[1,0],rot[0,0])
            target[z,:2]=(np.r_[np.asarray(cfg["base_xyz_m"][:2])-native.qpos[:2],0.]@rot)[:2]
            target[z,2:4]=[np.sin(heading),np.cos(heading)]
            target[z,4:7]=(native.site_xpos[site]-native.xpos[base])@rot
    phase=arr(ep,"judge_phase")[idx];time=arr(ep,"image_t")
    near=(np.linalg.norm(target[:,:2],axis=-1)<=.05)&(phase<=1)&(time>=2.)
    stage=np.where(phase>=3,"operation",np.where(phase==2,"pregrasp",np.where(phase==1,"settle",np.where(time==0,"home",np.where(time<2.,"raising",
        np.where(np.linalg.norm(o[:,:2],axis=-1)>.67*np.linalg.norm(o[0,:2]),"approach_early",np.where(np.linalg.norm(o[:,:2],axis=-1)>.33*np.linalg.norm(o[0,:2]),"approach_mid","approach_late")))))))
    return dict(path=str(ep),job=job,stage=stage,near=near,op=(phase>=2)&(phase<=6),
        phase=phase,legal=legal,truth=target,view=view,stamp=time,rgb=arr(raw,"rgb"),depth=arr(raw,"depth"),valid=arr(raw,"depth_valid"))
def membership(root):
    path=root/"A/perception-members.json"
    with (root/"A/perception-members.lock").open("a") as lk:
        fcntl.flock(lk,fcntl.LOCK_EX)
        if path.exists():return read(path)
        chosen=read(root/"A/selection.json")["selected"]
        eps=[root/f"B/full/{i:04d}/episode" for i in range(32)]
        if any(not (ep.parent/"result.json").exists() for ep in eps):raise ValueError("First 32 full attempts not complete")
        scenarios=[]
        for ep in eps:
            m=read(ep/"metadata.json");j=m["draw"]
            if j["split"]!="train" or j["look"]!=chosen:raise ValueError("Wrong training source "+str(ep))
            scenarios.append(dict(path=str(ep),metadata_sha256=digest(ep/"metadata.json"),draw=j["id"]))
        dev=[r["path"]+"/episode" for r in read(root/"A/dev-members.json")["cases"]]
        full=[str(root/f"A/full-development/A-full-dev{i:03d}/episode") for i in range(8)]
        # The first eight full cases subsume their own short prefixes. Use
        # exactly one physical history per dev draw in every configuration.
        dev=full+dev[8:]
        record=dict(train=scenarios,dev=dev,train_root=2026120301,development_root=2026120302,chosen=chosen)
        record["sha"]=signature(record);write(path,record);return record
def fit(root,size):
    folder=root/f"A/estimators/{size}";folder.mkdir(parents=True,exist_ok=True)
    with (folder/"train.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if (folder/"fit.json").exists():return
        members=membership(root);rng=np.random.default_rng(2026120301)
        torch.manual_seed(2412);torch.cuda.manual_seed_all(2412);torch.set_num_threads(1)
        data=[episode(root,r["path"],size) for r in members["train"]]
        scale_data=np.concatenate([a["legal"] for a in data])
        model=Estimator(size,scale_data.mean(0),scale_data.std(0).clip(.015)).cuda()
        opt=torch.optim.AdamW(model.parameters(),lr=.00045,weight_decay=.0001,fused=True)
        batch=8;span=8
        order=list(rng.permutation(len(data)));cursor=0
        def new():
            nonlocal cursor,order
            if cursor==len(order):order=list(rng.permutation(len(data)));cursor=0
            k=int(order[cursor]);cursor+=1;return (k,0)
        slots=[new() for _ in range(batch)];hidden=torch.zeros(1,batch,96,device="cuda");updates=0
        state=folder/"resume.pt"
        if state.exists():
            cp=load(state)
            if cp["membership"]!=members["sha"]:raise ValueError("Changed frozen estimation histories")
            model.load_state_dict(cp["model"]);opt.load_state_dict(cp["optimizer"]);hidden=cp["hidden"].cuda()
            updates=cp["updates"];slots=cp["slots"];cursor=cp["cursor"];order=cp["order"];rng.bit_generator.state=cp["rng"]
            torch.set_rng_state(cp["cpu_rng"]);torch.cuda.set_rng_state_all(cp["cuda_rng"])
        pending=folder/"inflight.json"
        if pending.exists() and read(pending)["update"]>updates:raise RuntimeError("Unacknowledged perception optimizer step; retain charge")
        for u in range(updates+1,4097):
            seq=[(data[k],np.minimum(np.arange(pos,pos+span),len(data[k]["truth"])-1),min(span,len(data[k]["truth"])-pos)) for k,pos in slots]
            fetch=lambda key:torch.as_tensor(np.stack([a[key][rows] for a,rows,_ in seq]),device="cuda")
            valid=torch.as_tensor(np.stack([np.arange(span)<n for _,_,n in seq]),device="cuda")
            images=[fetch(k).flatten(0,1) for k in ("rgb","depth","valid")]
            if size==256:vision=torch.cat([model.encode_image(*chunk) for chunk in zip(*[v.split(16) for v in images])]).reshape(batch,span,64)
            else:vision=model.encode_image(*images).reshape(batch,span,64)
            pred,pixel,next_h=model.sequence(vision,fetch("legal"),hidden)
            truth=fetch("truth");view=fetch("view").float();near=fetch("near")
            weight=valid.float()*(1.+2*near.float()+fetch("op").float())
            rm=F.smooth_l1_loss((pred-truth)/model.scale,torch.zeros_like(pred),reduction="none").mean(-1)
            uv=(view[...,3:5]/(size-1)*2.-1.).clamp(-2,2)
            vis=view[...,0];pixel_loss=F.smooth_l1_loss(pixel[...,:2],uv,reduction="none").mean(-1)*vis+F.binary_cross_entropy_with_logits(pixel[...,2],vis,reduction="none")
            loss=((rm+.02*pixel_loss)*weight).sum()/weight.sum()
            if not torch.isfinite(loss):raise ValueError("Nonfinite estimator loss")
            opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            write(pending,dict(update=u));opt.step();hidden=next_h.detach()
            for lane,((k,pos),(_,_,n)) in enumerate(zip(list(slots),seq)):
                if pos+n>=len(data[k]["truth"]):
                    slots[lane]=new();hidden[:,lane].zero_()
                else:slots[lane]=(k,pos+n)
            obj=dict(abi=ABI,size=size,updates=u,membership=members["sha"],model=model.state_dict(),optimizer=opt.state_dict(),
                slots=slots,order=order,cursor=cursor,rng=rng.bit_generator.state,hidden=hidden.cpu(),cpu_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all())
            save(state,obj)
            if u==1 or u%64==0:write(folder/"progress.json",dict(updates=u,loss=float(loss.detach()),size=size,phase="actual_supervised_fit"))
        deploy=folder/"deploy.pt";save(deploy,dict(abi=ABI,size=size,updates=4096,membership=members["sha"],model=model.state_dict()))
        write(folder/"fit.json",dict(size=size,updates=4096,weights=str(deploy),sha256=digest(deploy),feature_dim=64,resolution=size,membership=members["sha"]))
def predict(model,a):
    pred=[];hidden=None;device=next(model.parameters()).device
    with torch.no_grad():
        for start in range(0,len(a["legal"]),32):
            sl=slice(start,start+32)
            im=[torch.as_tensor(np.array(a[k][sl],copy=True),device=device) for k in ("rgb","depth","valid")]
            v=model.encode_image(*im)[None];legal=torch.as_tensor(a["legal"][sl],device=device)[None]
            z,_,hidden=model.sequence(v,legal,hidden);pred.append(z[0].cpu().numpy())
    return np.concatenate(pred)
def metrics(errors,mask):
    e=errors[mask]
    if not len(e):return dict(exposures=0,xy_p95_m=None,yaw_p95_deg=None,handle_p95_m=None)
    xy=np.linalg.norm(e[:,:2],axis=1);hand=np.linalg.norm(e[:,3:6],axis=1)
    return dict(exposures=len(e),xy_bias_m=e[:,:2].mean(0),xy_p50_m=np.median(xy),xy_p95_m=np.quantile(xy,.95),
        yaw_bias_deg=e[:,2].mean(),yaw_p50_deg=np.median(abs(e[:,2])),yaw_p95_deg=np.quantile(abs(e[:,2]),.95),
        handle_bias_m=e[:,3:6].mean(0),handle_p50_m=np.median(hand),handle_p95_m=np.quantile(hand,.95),axis_p95_deg=np.quantile(e[:,6],.95))
def error(pred,truth):
    psi=np.arctan2(pred[:,2],pred[:,3])-np.arctan2(truth[:,2],truth[:,3]);yaw=np.rad2deg(np.arctan2(np.sin(psi),np.cos(psi)))
    a=pred[:,7:10];b=truth[:,7:10];cos=(a*b).sum(1)/(np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)+1e-12)
    return np.column_stack((pred[:,:2]-truth[:,:2],yaw,pred[:,4:7]-truth[:,4:7],np.rad2deg(np.arccos(np.clip(cos,-1,1)))))
def evaluate(root,size):
    folder=root/f"A/estimators/{size}";spec=read(folder/"fit.json");m=load_encoder(spec["weights"])
    cols=[];case_report=[];members=membership(root)
    for ep in members["dev"]:
        a=episode(root,ep,size);pred=predict(m,a);df=error(pred,a["truth"]);j=a["job"];view=a["view"];panel=np.asarray(j["panel_rgb"])
        # Every 20-ms controller decision receives the most recent delivered exposure.
        # Report actual age and the error made when holding the estimator between exposures.
        ep_dir=Path(ep);t=np.load(ep_dir/"t.npy",mmap_mode="r");oracle=np.load(ep_dir/"oracle.npy",mmap_mode="r")
        n=len(oracle);idx=np.load(ep_dir/"image_index.npy",mmap_mode="r")[:n]
        age=t[:n]-a["stamp"][idx]
        if np.any(age<-.000001):raise ValueError("Future wrist frame in evaluation")
        true_dec=np.column_stack((oracle[:,:4],oracle[:,6:9],a["truth"][idx,7:10]))
        held=error(pred[idx],true_dec)
        phase=np.load(ep_dir/"judge_phase.npy",mmap_mode="r");near=(np.linalg.norm(oracle[:,:2],axis=1)<=.05)&(phase<=1)&(t[:n]>=2.)
        misses=(~(view[:,1]>.5)).astype(int);starts=np.flatnonzero(np.diff(np.r_[0,misses,0])==1);ends=np.flatnonzero(np.diff(np.r_[0,misses,0])==-1)
        case_report.append(dict(draw=a["job"]["id"],side=j["side"],pose=j["perturbation"],appearance=j["panel_rgb"],
            input_exposures=len(pred),controls=n,max_unseen_s=(int((ends-starts).max())*.1 if len(starts) else 0.),
            controls_with_held_image=int((age>.001).sum()),expired_over_100ms=int((age>.100001).sum()),age_p95_ms=float(np.quantile(age,.95)*1000),
            invalid_depth_fraction=float((1-view[:,2]).mean()),near_control=metrics(held,near),near_camera=metrics(df,a["near"]),
            operation_camera=metrics(df,a["op"]),axis_for_controls="axis angular error only measured on actual exposures"))
        cols.append(dict(errors=df,near=a["near"],op=a["op"],seen=view[:,1].astype(bool),stage=a["stage"],valid=view[:,2],
            side=np.repeat(j["side"],len(df)),pose=np.repeat("edge" if max(abs(j["perturbation"]["dx"])/.04,abs(j["perturbation"]["dy"])/.04,abs(j["perturbation"]["yaw"])/4)>.75 else "interior",len(df)),
            color=np.repeat(("red","green","blue")[panel.argmax()],len(df)),age=np.asarray(a["stamp"])*0))
    vals={k:np.concatenate([a[k] for a in cols]) for k in cols[0]}
    groups={"all":np.ones(len(vals["near"]),bool),"near_station":vals["near"],"operation":vals["op"],"visible":vals["seen"],"not_visible":~vals["seen"]}
    for key in ("stage","side","pose","color"):
        for item in np.unique(vals[key]):groups[key+"_"+str(item)]=vals[key]==item
    for side in ("pull","push"):
        for tag in ("stage","pose","color"):
            for ss in np.unique(vals[tag]):groups[side+"_"+tag+"_"+str(ss)]=(vals["side"]==side)&(vals[tag]==ss)
    res={}
    for name,sel in groups.items():
        res[name]=metrics(vals["errors"],sel)
        res[name].update(partial_handle_visible=int(vals["seen"][sel].sum()),missing_handle_fraction=float((~vals["seen"][sel]).mean()) if sel.any() else None,
                         invalid_depth_pixel_fraction=float((1-vals["valid"][sel]).mean()) if sel.any() else None)
    z=res["near_station"];h=res["operation"]
    passed=(z["exposures"]>0 and h["exposures"]>0 and z["xy_p95_m"]<=.005 and z["yaw_p95_deg"]<=.5 and h["handle_p95_m"]<=.005)
    result=dict(score_version="exact-terminal-shared-stream-coverage-v3",size=size,engineering_error_targets_met=bool(passed),development_episodes=len(cols),same_members=signature(members["dev"]),groups=res,per_draw=case_report)
    write(folder/"development.json",result);return result
def choose(root):
    membership(root);states=[read(p) for p in sorted(root.glob("A/estimators/*/development.json"))]
    if not {64,128}.issubset({x["size"] for x in states}):raise ValueError("Both 64 real baseline and 128 needed")
    def score(x):
        z=x["groups"]["near_station"];h=x["groups"]["operation"]
        vals=(z["xy_p95_m"],z["yaw_p95_deg"],h["handle_p95_m"])
        return sum((v/b if v is not None else 1e5) for v,b in zip(vals,(.005,.5,.005)))
    states=[r if r.get("score_version")=="exact-terminal-shared-stream-coverage-v3" else evaluate(root,r["size"]) for r in states]
    best=min(states,key=score);model=read(root/f"A/estimators/{best['size']}/fit.json")
    out=dict(selected=model,target_met=best["engineering_error_targets_met"],gate_passed=False,
             needs_256=not any(x["engineering_error_targets_met"] for x in states) and not any(x["size"]==256 for x in states),
             estimates=[dict(size=x["size"],relative_engineering_target=score(x),matched_dev=x["same_members"]) for x in states],
             awaiting="finite estimated-navigation versus matched same-interface teacher")
    write(root/"A/estimator-best.json",out);return out
def cli():
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,required=True);p.add_argument("--stage",choices=["fit","select"],required=True)
    p.add_argument("--size",type=int,choices=(64,128,256));a=p.parse_args()
    if a.stage=="fit":
        if a.size==256 and not read(a.root/"A/estimator-best.json")["needs_256"]:raise ValueError("Third configuration not warranted")
        fit(a.root,a.size);evaluate(a.root,a.size)
    else:choose(a.root)
if __name__=="__main__":cli()

