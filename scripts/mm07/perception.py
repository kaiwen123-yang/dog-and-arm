"""Expanded recurrent perception training with matched immutable episodes and fully causal exposure streams."""
import collections
from functools import lru_cache
from pathlib import Path
import time
import mujoco as mj
import numpy as np
import torch
from torch.nn import functional as F
from scripts.mm07 import budget
from scripts.mm07.common import ROOT,OLD,TASKS,now,read,write,digest,signature
from scripts.mm07.sensors import ExtraSensors,Vision,odometry,SENSOR_ABI
from scripts.mm07.train import Saves,cpu_copy,persist
from scripts.multimodal.obs_look import project_points
from scripts.multimodal.obs_native import prepare_plant,appearance

def prepare():
    dest=ROOT/"L3/members.json"
    if dest.is_file():return read(dest)
    teacher=[OLD/f"B/full/{i:04}/episode" for i in range(512)]
    extra=[]
    for s in (1701,1702,1703):
        for i in range(0,128,4):extra.append(OLD/f"C/O-ANA/{s}/r4/dagger/{i:04}/episode")
    wide=[Path(read(p)["episode"]) for p in sorted((ROOT/"data/sensor").glob("*.json"))]
    if len(wide)<4:raise ValueError("Await four measured off-axis training views")
    members=[];xtx=np.zeros((4,4));xty=np.zeros(4)
    for ep in teacher+extra+wide:
        m=read(ep/"metadata.json");job=m["draw"]
        if job["split"]!="train":raise ValueError("Crossed training split")
        if not (ep/"rgb.npy").is_file():raise ValueError("Missing measured camera stream")
        if ep in teacher:
            y=np.load(ep/"oracle.npy",mmap_mode="r")[::5,14].astype("d");n=len(y)
            x=np.load(ep/"proprio.npy",mmap_mode="r")[::5,35:39][:n].astype("d");xtx+=x.T@x;xty+=x.T@y
        members.append(dict(path=str(ep),meta_sha=digest(ep/"metadata.json"),draw=job["id"]))
    dev=[str(p) for p in sorted((OLD/"A/full-development").glob("*/episode"))]
    out=dict(members=members,sha=signature(members),legacy_teachers=len(teacher),legacy_offtrack=len(extra),new_off_axis=len(wide),
             development=dev,odometry=np.linalg.solve(xtx+1.e-6*np.eye(4),xty),sensors=SENSOR_ABI,at=now())
    write(dest,out);return out

@lru_cache(maxsize=12)
def load_ep(path):
    ep=Path(path);meta=read(ep/"metadata.json");j=meta["draw"]
    names=("t","image_t","proprio","previous_action","executor","oracle","judge_phase","qpos","qvel","rgb","depth","depth_valid")
    a={k:np.load(ep/(k+".npy"),mmap_mode="r") for k in names}
    if a["rgb"].shape[1:3]!=(128,128):raise ValueError("Mismatched wrist acquisition size")
    at=np.searchsorted(a["t"],a["image_t"]-1.e-8);valid=at<len(a["oracle"])
    return a,j,at[valid]
@lru_cache(maxsize=2)
def lab_plant(side):
    m=prepare_plant(ROOT,side,15);return m,mj.MjData(m)
@lru_cache(maxsize=2)
def extra_cam(side):return ExtraSensors(side)

@lru_cache(maxsize=16)
def stream(path,variant):
    a,j,at=load_ep(path);n=len(at);idx=np.arange(n);task=TASKS.index((j["side"],j["goal"]));m,d=lab_plant(j["side"])
    site=m.site("door_single_"+("front" if j["side"]=="pull" else "back")+"_handle").id
    grip=m.geom("door_single_"+("front" if j["side"]=="pull" else "back")+"_handle_grip").id;base=m.body("m1_base_link").id
    legal=np.column_stack((a["proprio"][at],a["previous_action"][at],a["executor"][at],np.tile(np.eye(4,dtype="f")[task],(n,1)))).astype("f")
    o=a["oracle"][at];axis=[];view=[];s=None;odom=[];coefs=np.array(read(ROOT/"L3/members.json")["odometry"])
    for ii,k in enumerate(at):
        d.qpos[:]=a["qpos"][k];mj.mj_kinematics(m,d);mj.mj_camlight(m,d)
        axis.append(d.geom_xmat[grip].reshape(3,3)[:,2]@d.xmat[base].reshape(3,3))
        uv,z=project_points(m,d,d.site_xpos[site][None],128);u,v=np.rint(uv[0]).astype(int)
        seen=0<=u<128 and 0<=v<128 and z[0]>.05 and bool(a["depth_valid"][ii,v,u]) and abs(a["depth"][ii,v,u]-z[0])<.035
        view.append([*np.clip(uv[0]/127*2-1,-2,2),float(seen)])
        s,vv=odometry(a["proprio"][k],a["image_t"][ii],coefs,s);odom.append(vv)
    extra={}
    if variant in ("E2","E3"):
        folder=ROOT/"L3/extra"/signature([path,SENSOR_ABI]);ok=folder/"ready.json"
        import fcntl
        folder.mkdir(exist_ok=True,parents=True)
        with (folder/"lock").open("a") as lk:
            fcntl.flock(lk,fcntl.LOCK_EX)
            if not ok.exists():
                cam=extra_cam(j["side"]);cam.reset(j)
                front=np.lib.format.open_memmap(folder/"front.npy",mode="w+",dtype="u1",shape=(n,128,128,3));lid=[]
                for i,k in enumerate(at):
                    front[i],rr=cam.capture(a["qpos"][k],a["qvel"][k]);lid.append(rr)
                front.flush();np.save(folder/"lidar.npy",np.asarray(lid))
                write(ok,dict(source=path,exposures=n,physics_steps=0,acquisition="render at the stored causal exposure pose"))
        extra=dict(front=np.load(folder/"front.npy",mmap_mode="r"),range_odom=np.column_stack((np.load(folder/"lidar.npy")/5,odom)).astype("f"))
    return dict(rgb=a["rgb"],depth=a["depth"],valid=a["depth_valid"],legal=legal,truth=np.column_stack((o[:,:4],o[:,6:9],axis)).astype("f"),
        view=np.asarray(view,"f"),phase=a["judge_phase"][at],n=n,**extra)

def images(m,inputs):
    return m.features(inputs["rgb"],inputs["depth"],inputs["valid"],inputs.get("front"),inputs.get("range_odom"))

@torch.no_grad()
def score(net,members):
    errs=[];near=[];op=[]
    for ep in members["development"]:
        a=stream(ep,net.variant);h=None
        for start in range(0,a["n"],16):
            stop=min(start+16,a["n"]);inds=slice(start,stop);dev=next(net.parameters()).device
            z={k:torch.tensor(a[k][inds],device=dev) for k in ("rgb","depth","valid","front","range_odom") if k in a}
            feat=images(net,z);p,_,h=net.sequence(feat[None],torch.tensor(a["legal"][inds],device=dev)[None],h)
            pred=p[0].cpu().numpy();true=a["truth"][inds]
            angle=np.arctan2(pred[:,2],pred[:,3])-np.arctan2(true[:,2],true[:,3])
            errs.extend(np.column_stack((np.linalg.norm(pred[:,:2]-true[:,:2],axis=1),np.abs(np.rad2deg(np.arctan2(np.sin(angle),np.cos(angle)))),
                                         np.linalg.norm(pred[:,4:7]-true[:,4:7],axis=1))))
            near.extend((np.linalg.norm(true[:,:2],axis=1)<=.05)&(a["phase"][inds]<=1));op.extend((a["phase"][inds]>=2)&(a["phase"][inds]<=6))
    arr=np.asarray(errs);xy,yaw=np.quantile(arr[near,:2],.95,axis=0);handle=np.quantile(arr[op,2],.95)
    return dict(development_episodes=len(members["development"]),near_n=int(sum(near)),op_n=int(sum(op)),xy_p95_m=float(xy),yaw_p95_deg=float(yaw),
        handle_p95_m=float(handle),strict_precision=bool(xy<=.005 and yaw<=.5 and handle<=.005))

def fit(variant,rung):
    torch.set_num_threads(1);torch.manual_seed(2701);members=prepare();paths=[x["path"] for x in members["members"]]
    folder=ROOT/"L3"/variant;folder.mkdir(exist_ok=True,parents=True);rng=np.random.default_rng(2701)
    net=Vision(variant).cuda();norm=read(ROOT/"data/base.json")["normalizer"]
    net.mean.copy_(torch.tensor(norm["mean"][:83],device="cuda"));net.std.copy_(torch.tensor(norm["std"][:83],device="cuda"))
    opt=torch.optim.AdamW(net.parameters(),lr=4.5e-4,weight_decay=1e-4,fused=True)
    order=list(map(int,rng.permutation(len(paths))));pos=0
    def new():
        nonlocal pos,order
        if pos==len(order):order=list(map(int,rng.permutation(len(paths))));pos=0
        k=order[pos];pos+=1;return k,0
    batch=4;span=8;slots=[new() for _ in range(batch)];hidden=torch.zeros(1,batch,96,device="cuda");u=0
    dur=folder/"durable.json"
    if dur.exists():
        r=read(dur);assert digest(r["path"])==r["sha256"]
        cp=torch.load(r["path"],map_location="cpu",weights_only=False);assert cp["data_sha"]==members["sha"]
        u=cp["updates"];net.load_state_dict(cp["model"]);opt.load_state_dict(cp["optimizer"]);rng.bit_generator.state=cp["rng"]
        slots=cp["slots"];order=cp["order"];pos=cp["pos"];hidden=cp["hidden"].cuda()
    if u>=rung:return
    tx=budget.begin(f"{variant}-{rung}","perception-"+variant);pending=room=0;save=Saves(folder,u);paid=False
    def pkg():return dict(abi="mm07-sensors-v1",variant=variant,size=128,updates=u,model=net.state_dict(),data_sha=members["sha"],odometry=members["odometry"],sensor_abi=SENSOR_ABI)
    def full():return pkg()|dict(optimizer=opt.state_dict(),rng=rng.bit_generator.state,slots=slots,order=order,pos=pos,hidden=hidden)
    try:
        while u<rung and not (ROOT/"STOP").exists():
            if not room:room=budget.reserve(tx,min(32,rung-u),pending);pending=0
            if not room:break
            batchrows=[]
            for k,t in slots:
                a=stream(paths[k],variant);n=min(span,a["n"]-t);ix=np.minimum(np.arange(t,t+span),a["n"]-1)
                batchrows.append((a,ix,n))
            def field(key):return torch.tensor(np.stack([a[key][ix] for a,ix,n in batchrows]),device="cuda")
            inps={k:field(k).flatten(0,1) for k in ("rgb","depth","valid","front","range_odom") if k in batchrows[0][0]}
            valid=torch.tensor(np.stack([np.arange(span)<n for a,ix,n in batchrows]),device="cuda")
            v=images(net,inps).reshape(batch,span,-1);pred,pixel,newh=net.sequence(v,field("legal"),hidden)
            truth=field("truth");view=field("view");ph=field("phase");weight=valid*(1.+2*(ph==1)+(ph>=2))
            rm=F.smooth_l1_loss(pred/net.scale,truth/net.scale,reduction="none").mean(-1)
            aux=F.smooth_l1_loss(pixel[...,:2],view[...,:2],reduction="none").mean(-1)*view[...,2]+F.binary_cross_entropy_with_logits(pixel[...,2],view[...,2],reduction="none")
            loss=((rm+.02*aux)*weight).sum()/weight.sum()
            if not torch.isfinite(loss):raise ValueError("Bad sensor loss")
            opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            paid=True;opt.step();paid=False;pending+=1;room-=1;u+=1;hidden=newh.detach()
            for i,((k,t),(a,ix,n)) in enumerate(zip(list(slots),batchrows)):
                if t+n>=a["n"]:slots[i]=new();hidden[:,i].zero_()
                else:slots[i]=(k,t+n)
            save.acknowledge()
            if u%64==0 or u==1:write(folder/"progress.json",dict(at=now(),updates=u,durable=save.durable,loss=float(loss.detach()),member_count=len(paths),cohort=members["sha"]))
            if u%1024==0:
                path=folder/f"deploy-u{u:07}.pt";persist(path,cpu_copy(pkg()))
                write(path.with_suffix(".json"),dict(path=str(path),sha256=digest(path),updates=u,variant=variant))
            if u-save.durable>=4096 or (not save.pending and time.monotonic()-save.last_capture>=600):save.checkpoint(u,full())
        save.checkpoint(u,full(),True);save.finish();budget.close(tx,pending,0,"done",f"{u} durable",True);tx=None
        if u==rung:
            snap=read(folder/f"deploy-u{u:07}.json")
            write(folder/f"rung-{u}.json",snap|dict(offline=score(net.eval(),members),at=now()))
    except BaseException as exc:
        save.finish()
        if tx is not None:budget.close(tx,pending,0,"failed",repr(exc),False,int(paid))
        raise
if __name__=="__main__":
    import sys
    if sys.argv[1]=="prepare":prepare()
    else:fit(sys.argv[1],int(sys.argv[2]))
