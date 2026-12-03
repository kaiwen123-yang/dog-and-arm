"""Stream source episodes and compute seed-specific spatial/causal inputs, never cache task time."""
from pathlib import Path
import fcntl
import os
import numpy as np
import torch
from scripts.multimodal.mm05_common import read,write,signature,digest,TASKS,TRAIN,PREV
from scripts.multimodal.mm06_policy import ROOT,LEGACY,initial,locked_backbone,backbone_input,bounds,precision
from scripts.multimodal.mm04_c_targets import labels,target_file,SCALES

PHASE_GROUP=np.array([0,0,1,1,2,2,3,3,3,4,5,5],np.int8)
def manifest():
    path=ROOT/"A/members.json";path.parent.mkdir(parents=True,exist_ok=True)
    with (path.with_suffix(".lock")).open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if path.exists():return read(path)
        new=read(ROOT/"D/teacher/ready.json")
        if new["count"]!=48:raise ValueError("Incomplete registered initial collection")
        sources=[(ep,"P6-legacy") for ep in sorted((LEGACY/"D/bank").glob("*/episode"))]
        sources.extend((Path(ep),"P6-active-look") for ep in new["episodes"])
        sources.extend((Path(ep),"old-student-corrections") for ep in read(PREV/"inputs/c-members.json")[:12])
        fixed=list(sorted((LEGACY/"D/main/M05-CUR/1701/block2/development").glob("*/episode")))
        sources.extend((ep,"fixed-public") for ep in fixed if read(ep/"metadata.json")["scene_id"]=="va_pose")
        rows=[]
        for ep,source in sources:
            m=read(ep/"metadata.json")
            if m.get("parent_clock_start_s",0)!=0:continue
            if source!="fixed-public" and (m["scene_id"] not in TRAIN or m["split"]!="train"):raise ValueError(str(ep))
            rows.append(dict(source=source,path=str(ep),scene=m["scene_id"],side=m["side"],goal=m["target_deg"],id=signature(str(ep))[:20],metadata_sha=digest(ep/"metadata.json")))
        out=dict(episodes=rows,sha=signature(rows))
        write(path,out);return out

def feature_path(seed,member):
    return ROOT/"A/features"/str(seed)/(member["id"]+".npz")

def prepare_labels(member):
    ep=Path(member["path"])
    common=target_file(PREV,ep)
    if common.exists():
        with np.load(common) as ar:
            if str(ar["source"])==str(ep):return common
    root=ROOT/"A/labels"/member["id"]
    p=target_file(root,ep);p.parent.mkdir(parents=True,exist_ok=True)
    with p.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        labels(root,ep,public_evaluation=member["source"]=="fixed-public")
    return p

@torch.no_grad()
def prepare(seed):
    precision();device="cuda"
    ident=initial(seed);enc,vocab=locked_backbone(ident,device)
    for number,member in enumerate(manifest()["episodes"]):
        output=feature_path(seed,member)
        if output.exists():continue
        ep=Path(member["path"]);meta=read(ep/"metadata.json")
        ar=lambda key:np.load(ep/(key+".npy"),mmap_mode="r")
        p,prev,t,ix,st=[ar(k) for k in ("proprio","previous_action","t","image_index","image_t")]
        n=len(ar("substeps"))
        lab=prepare_labels(member)
        with np.load(lab) as f:target=f["targets"]/np.asarray(SCALES,"f");mask=f["mask"]
        assert len(target)==n and t[0]<1.e-7
        rgb,depth,valid=[ar(k) for k in ("rgb","depth","depth_valid")]
        texts=torch.tensor([vocab.encode(meta["task_text"])]*16,device=device)
        text=enc.encode_text(texts)
        vi=[]
        for i in range(0,len(rgb),16):
            idx=np.minimum(np.arange(i,i+16),len(rgb)-1)
            vs=[torch.as_tensor(np.ascontiguousarray(x[idx]),device=device) for x in (rgb,depth,valid)]
            vi.append(enc.encode_visual(*vs)[:min(16,len(rgb)-i)])
        vision=torch.cat(vi);feats=[]
        ix=np.asarray(ix,dtype=np.int64);dt=np.r_[.02,np.diff(t)][:n]
        ages=t[:n]-st[ix[:n]]
        if min(ages)<-1e-7:raise ValueError("future frame")
        sens=np.stack((ages/.1,np.ones(n),dt/.02),-1).astype("f")
        for j in range(0,n,16):
            idx=np.minimum(np.arange(j,j+16),n-1);hist=np.maximum(idx[:,None]+np.arange(-9,1),0)
            tensors=[torch.as_tensor(np.ascontiguousarray(x),device=device,dtype=torch.float32) for x in (p[hist],prev[hist],sens[idx])]
            out=backbone_input(enc,vision[ix[idx]],text,*tensors,torch.zeros(16,18,device=device))
            feats.append(out[:min(16,n-j),:-18].cpu().numpy())
        if member["source"]=="fixed-public":
            valid=np.zeros(n,bool);teacher=np.zeros((n,9),"f")
        else:
            valid=np.asarray(ar("expert_label_valid"),bool) & np.isfinite(ar("expert_action_target")).all(-1)
            teacher=np.column_stack((ar("expert_request")/np.array([.07,.08]), ar("expert_action_target")[:,16:])).astype("f")
        phase=ar("judge_phase").astype(int)
        output.parent.mkdir(exist_ok=True,parents=True)
        tmp=output.with_name("."+output.name+"."+str(os.getpid()))
        with tmp.open("wb") as stream:
            np.savez(stream,x=np.concatenate(feats),q=p[:n,16:22],prior=prev[:n,16:22],
                     dt=dt.astype("f"),valid=valid,teacher=teacher,aux=target,mask=mask,phase=phase,stage=PHASE_GROUP[phase],
                     conflict_inputs="actual sent references",first=np.arange(n)==0,ix=ix[:n],t=t[:n])
        tmp.replace(output)
        if number%12==0:print("encoded",seed,number,member["path"],flush=True)
    write(ROOT/f"A/features/{seed}/ready.json",dict(seed=seed,members=manifest()["sha"],source=ident))

def arrays(seed,member,limits):
    with np.load(feature_path(seed,member)) as f:
        q,ref,first,dt=[f[k] for k in ("q","prior","first","dt")]
        p=np.zeros((len(q),52),"f");p[:,16:22]=q
        prev=np.zeros((len(q),23),"f");prev[:,16:22]=ref
        older=np.roll(prev,1,axis=0);older[0]=prev[0]
        e,conflict,relax=bounds(p,prev,older,first,dt,limits)
        return dict(x=np.concatenate((f["x"],e),axis=1),e=e,conflict_count=conflict.sum(0),max_relaxation=relax.max(1),
                    **{k:f[k] for k in ("valid","teacher","aux","mask","stage","phase","t","ix")})
if __name__=="__main__":
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument("--seed",type=int,required=True)
    prepare(ap.parse_args().seed)

