"""Freeze cause-only onboard features for supervision; runtime uses current sensor observations."""
import fcntl
from pathlib import Path
import numpy as np
import torch
from scripts.mm07.common import ROOT,read,write,digest,signature,sha_columns,now
from scripts.mm07.data import feature_arrays
from scripts.mm07.perception import stream,images
from scripts.mm07.sensors import load_vision

def materialize(sensor,rung):
    sh=digest(sensor);folder=ROOT/"data/visual"/sh;folder.mkdir(exist_ok=True,parents=True);p=folder/f"members-{rung}.json"
    with (folder/"lock").open("a") as handle:
        fcntl.flock(handle,fcntl.LOCK_EX)
        old=read(ROOT/"data/base.json")
        if not p.exists():
            net,pkg=load_vision(sensor,"cuda")
            entries=list(old["members"])
            if rung>65536:entries +=[read(q) for q in (ROOT/"data/new").glob("*.json") if Path(read(q)["episode"],"rgb.npy").exists()]
            members=[];total=0;sx=np.zeros(110);ss=np.zeros(110)
            for m in entries:
                ep=Path(m["episode"]);ident=signature([sh,m["key"]]);cache=folder/(ident+".json")
                if not cache.exists():
                    a=stream(str(ep),pkg["variant"]);h=None;features=[]
                    with torch.inference_mode():
                        for begin in range(0,a["n"],32):
                            ix=slice(begin,min(a["n"],begin+32))
                            z={k:torch.tensor(a[k][ix],device="cuda") for k in ("rgb","depth","valid","front","range_odom") if k in a}
                            vis=images(net,z);legal=torch.tensor(a["legal"][ix],device="cuda");join=net.join(torch.cat((vis,((legal-net.mean)/net.std).clamp(-10,10)),-1))
                            states,h=net.gru(join[None],h)
                            features.append(torch.cat((net.head(states)*net.scale,states[...,:15]),-1)[0].cpu().numpy())
                    x,y,valid,ph,app,meta=feature_arrays(ep);idx=np.load(ep/"image_index.npy",mmap_mode="r")[:len(y)]
                    x[:,85:]=np.concatenate(features)[idx];valid[:m["loss_from"]]=False
                    teacher=np.load(ep/"execution_source.npy",mmap_mode="r").astype(bool)
                    if m["source"] not in ("teacher","clean_teacher_suffix"):teacher[:]=False
                    key=sha_columns((x,y,valid,ph,teacher,app));f=ROOT/"data/shards"/key;f.mkdir(parents=True,exist_ok=True)
                    for k,v in dict(x=x,y=y,valid=valid,phase=ph,teacher=teacher,applied=app).items():np.save(f/(k+".npy"),v)
                    mm=m|dict(key=key,sensor_sha=sh,visual=True);write(f/"ready.json",mm);write(cache,mm)
                mm=read(cache);key=mm["key"];x=np.load(ROOT/"data/shards"/key/"x.npy",mmap_mode="r").astype("d");total+=len(x);sx+=x.sum(0);ss+=(x*x).sum(0);members.append(key)
            mean=sx/total
            write(p,dict(keys=members,sha=signature(members),normalizer=dict(mean=mean,std=np.sqrt(np.maximum(0,ss/total-mean**2)).clip(.01)),sensor=sh))
        ver=read(p);old["normalizer"]=ver["normalizer"];return ver,old
def fit(family,seed,rung,sensor):
    from scripts.mm07.train import train
    if not any((ROOT/"gates").glob("visual-*.json")) and not any((ROOT/"gates").glob("early-*.json")):raise ValueError("Missing sensor admission")
    train(family,int(seed),int(rung),visual=sensor)
if __name__=="__main__":
    import sys
    fit(*sys.argv[1:])
