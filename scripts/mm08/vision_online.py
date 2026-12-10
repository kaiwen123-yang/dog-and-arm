"""One bounded GPU learner for the verified MM08 wrist stream. Development only."""
import numpy as np
import torch
import sys
from scripts.mm08.runtime import *
from scripts.mm08.io8 import *
from scripts.mm07.sensors import load_vision
D=R/"L5/E0-wide-v1"
BATCH=16
SPAN=8
CHUNK=500
BLOCK=4096
SEED=812101
def rollout(name,split):
    p=R/"cases"/name
    row=read(p/"result.json"); spec=read(p/"spec.json")
    if row["split"]!=split or row["mode"]!="capture" or spec["split"]!=split or row["draw"]!=f"MM08-{split}-{spec['i']:06d}":
        raise ValueError("wrong split or draw")
    if split=="train":
        checked=read(R/"audit/views"/(name+".json"))
        assert checked["id"]==row["id"] and checked["draw"]==row["draw"]
        assert checked["state"]==[[f.stat().st_size,f.stat().st_mtime_ns,f.stat().st_ino] for f in [p/t for t in ("spec.json","result.json","labels.npy","motion.npz","wrist.npz")]]
    with np.load(p/"motion.npz") as m:times=m["t"]
    labels=np.load(p/"labels.npy",mmap_mode="r")
    with np.load(p/"wrist.npz") as a:
        stamps=a["image_t"]; ticks=np.searchsorted(times,stamps-1e-8);ticks=ticks[ticks<len(labels)]
        n=len(ticks)
        if not n or np.max(abs(times[ticks]-stamps[:n]))>1e-6:raise ValueError("misaligned exposure")
        x=labels[ticks,:83].copy()
        o=a["oracle"][ticks]
        assert np.allclose(o[:,:4],labels[ticks,85:89])
        truth=np.c_[o[:,:4],o[:,6:9]].astype("f")
        return dict(rgb=a["rgb"][:n],depth=a["depth"][:n].astype(np.float16),valid=a["depth_valid"][:n].astype(bool),legal=x,truth=truth)
def plan_dev():
    jobs=[dict(name=f"wideval-{i:03}",role="L5_closed",mode="capture",i=i,split="perception_dev",collect=True,end=3) for i in range(64)]
    seal(R/"plans/vision-dev64.json",jobs)
def ready(name):return (R/"audit/views"/(name+".json")).is_file()
def members(k):
    # Every block adds 500 never-before-used trajectories, with up to 125 older ones for rehearsal.
    new=[f"view-{i:04}" for i in range(512+k*CHUNK,512+(k+1)*CHUNK)]
    old=[] if k==0 else [f"view-{i:04}" for i in np.random.default_rng([SEED,k]).choice(np.arange(512,512+k*CHUNK),size=125,replace=False)]
    return new+old
def cohort(k,paths):
    ids=[read(R/"audit/views"/(x+".json")) for x in paths]
    assert len({x["physical"] for x in ids})==len(paths)
    record=dict(block=k,seed=SEED,draws=[x["draw"] for x in ids],inputs=key(ids),observations="RGB-D and 83 causal proprioceptive, previous action, executor, task values at exposure",
        targets="relative xy, sin and cos of heading, relative 3D handle, privileged labels only",new=CHUNK,rehearsal=len(paths)-CHUNK)
    seal(D/f"block-{k:02}.json",record)
    lengths=np.array([x["frames"] for x in ids])
    capacity=int(lengths.sum())
    if capacity*100000>34*G:raise ValueError("unexpected camera cohort size")
    arrays={};slices=[];pos=0
    for j,name in enumerate(paths):
        a=rollout(name,"train");count=len(a["legal"])
        if not arrays:
            arrays={x:torch.empty((capacity,*y.shape[1:]),device="cuda",dtype=torch.as_tensor(y).dtype) for x,y in a.items()}
        for x,y in a.items():arrays[x][pos:pos+count].copy_(torch.from_numpy(y))
        slices.append((pos,count));pos+=count
        if j%25==0:
            write(D/"worker.json",dict(state="loading_verified_exposures",at=now(),block=k,loaded=j+1,frames=pos,updates=k*BLOCK,pid=os.getpid()))
    return arrays,slices,key(record)
def forward(net,data,idx,h):
    v=net.features(data["rgb"][idx],data["depth"][idx].float(),data["valid"][idx])
    return net.sequence(v.reshape(h.shape[1],-1,64),data["legal"][idx].reshape(h.shape[1],-1,83),h)
@torch.no_grad()
def dev(net,u,hsh):
    paths=[f"wideval-{j:03}" for j in range(64)]
    if not all((R/"cases"/p/"result.json").exists() for p in paths):return
    net.eval();values=[];detail=[]
    for p in paths:
        a=rollout(p,"perception_dev");n=len(a["legal"]);data={k:torch.as_tensor(v,device="cuda") for k,v in a.items()};h=torch.zeros(1,1,96,device="cuda");pred=[]
        for j in range(0,n,64):
            y,_,h=forward(net,data,torch.arange(j,min(n,j+64),device="cuda"),h)
            pred.append(y[0,:,:7].cpu().numpy())
        y=np.vstack(pred);truth=a["truth"];mask=np.linalg.norm(truth[:,:2],axis=1)<=.05
        delta=np.arctan2(y[:,2],y[:,3])-np.arctan2(truth[:,2],truth[:,3])
        errs=np.c_[1000*np.linalg.norm(y[:,:2]-truth[:,:2],axis=1),abs(np.rad2deg(np.arctan2(np.sin(delta),np.cos(delta)))),1000*np.linalg.norm(y[:,4:7]-truth[:,4:7],axis=1)]
        if not np.isfinite(errs).all():raise FloatingPointError("non-finite development prediction")
        values.extend(errs[mask])
        detail.append(dict(case=p,exposures=n,near=int(mask.sum()),near_p95=np.quantile(errs[mask],.95,axis=0).tolist() if mask.any() else None))
    write(D/f"dev-u{u}.json",dict(at=now(),sha=hsh,episodes=len(paths),near_episodes=sum(v["near"]>0 for v in detail),near_frames=len(values),
          near_p95_xy_mm_yaw_deg_handle_mm=np.quantile(values,.95,axis=0).tolist() if values else None,coverage=detail,confirmation=False,gate_release=False))
    net.train()
def main():
    plan_dev()
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    parent=read(O/"L3/E0/rung-262144.json")
    assert sha(parent["path"])==parent["sha256"]
    assert BLOCK*10<=REG["additional_learner_update_caps"]["perception_total"]
    seal(D/"protocol.json",dict(seed=SEED,code=sha(__file__),parent=parent["sha256"],batch=BATCH,span=SPAN,updates_per_block=BLOCK,
         unique_episodes=5000,training_split=sha(R/"splits/train.json"),dev_split=sha(R/"splits/perception_dev.json"),confirmation="sealed"))
    checkpoint=D/"resume.pt";saved=torch.load(checkpoint,map_location="cpu",weights_only=False) if checkpoint.exists() else None
    u=0 if saved is None else saved["updates"];net=None
    for k in range(u//BLOCK,10):
        names=members(k)
        while True:
            if (R/"STOP").exists():return
            n=sum(ready(p) for p in names)
            if n==len(names) and admit(memory(),2*G)[0] and gpu()["free_MiB"]>36000:break
            write(D/"worker.json",dict(at=now(),state="waiting_for_cohort_or_headroom",updates=u,block=k,available=n,required=len(names),pid=os.getpid()))
            time.sleep(12)
        if net is None:
            net,pkg=load_vision(parent["path"],"cuda");net.train()
            opt=torch.optim.AdamW(net.parameters(),lr=7e-5,weight_decay=1e-4,fused=True)
            if saved:
                net.load_state_dict(saved["model"]);opt.load_state_dict(saved["optimizer"])
        data,slices,signature=cohort(k,names)
        rng=np.random.default_rng([SEED,k])
        order=list(map(int,rng.permutation(len(names))));pos=0
        def new():
            nonlocal order,pos
            if pos==len(order):order=list(map(int,rng.permutation(len(names))));pos=0
            i=order[pos];pos+=1
            return (i,0)
        slots=[new() for _ in range(BATCH)];h=torch.zeros(1,BATCH,96,device="cuda")
        if saved and u%BLOCK:
            assert saved["signature"]==signature and saved["block"]==k
            h=saved["hidden"].cuda();rng.bit_generator.state=saved["rng"];order=saved["order"];pos=saved["pos"];slots=saved["slots"]
        saved=None;tic=time.monotonic();start=u
        while u<(k+1)*BLOCK:
            base=np.array([slices[i][0]+t for i,t in slots])
            length=np.array([min(SPAN,slices[i][1]-t) for i,t in slots])
            ix=np.arange(SPAN)[None,:]
            idx=torch.as_tensor((base[:,None]+np.minimum(ix,length[:,None]-1)).reshape(-1),device="cuda")
            mask=torch.as_tensor(ix<length[:,None],device="cuda")
            y,_,nh=forward(net,data,idx,h)
            target=data["truth"][idx].reshape(BATCH,SPAN,7)
            error=((y[:,:,:7]-target)/net.scale[:7]).square()
            loss=(error.mean(2)*mask).sum()/mask.sum()
            opt.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True);opt.step()
            h=nh.detach();u+=1
            for j,(i,t) in enumerate(slots):
                if t+SPAN>=slices[i][1]:slots[j]=new();h[:,j].zero_()
                else:slots[j]=(i,t+SPAN)
            if u%64==0:
                info=dict(state="optimizing",at=now(),pid=os.getpid(),updates=u,block=k,loss=loss.item(),updates_per_s=(u-start)/(time.monotonic()-tic),
                     peak_allocated_MiB=round(torch.cuda.max_memory_allocated()/2**20),unique_available=CHUNK*(k+1),data=signature)
                write(D/"progress.json",info);write(D/"worker.json",info);append(D/"curve.jsonl",info)
            if u%512==0 or (R/"STOP").exists():
                weights=dict(abi="mm07-sensors-v1",variant="E0",size=128,updates=u,model=net.state_dict(),odometry=pkg["odometry"],
                             sensor_abi=pkg["sensor_abi"],signature=signature,parent=parent["sha256"],block=k)
                with atomic(checkpoint) as f:torch.save(weights|dict(optimizer=opt.state_dict(),hidden=h,order=order,pos=pos,slots=slots,rng=rng.bit_generator.state),f)
                if (R/"STOP").exists():return
        path=D/f"u{u}.pt"
        with atomic(path) as f:torch.save(weights,f)
        hsh=sha(path)
        write(path.with_suffix(".json"),info|dict(sha256=hsh))
        del data
        torch.cuda.empty_cache()
        dev(net,u,hsh)
        print(now(),"trained",u,"on",len(names),"trajectories, including replay",flush=True)
    write(D/"worker.json",dict(at=now(),state="complete",updates=u,unique=5000))
if __name__=="__main__":
    with mutex(D/"learner.lock",False):main()
