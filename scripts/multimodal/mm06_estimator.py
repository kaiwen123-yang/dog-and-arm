"""Held-fixed input histories for H06 and the MM05 memory estimator."""
import argparse
from pathlib import Path
import numpy as np
import torch
from scripts.multimodal.mm05_common import read,write,digest,signature
from scripts.multimodal.mm06_policy import ROOT,LEGACY,Group06,ABI
from scripts.multimodal.mm06_features import manifest,arrays,SCALES
from scripts.multimodal.mm06_common_bc import center,load_checkpoint
from scripts.multimodal.mm05_memory import load_adapter
from scripts.multimodal.mm05_task_graph import Graph
from scripts.multimodal.mm05_data import raw_obs

@torch.no_grad()
def evaluate(seed):
    parent=center(seed)/"best.pt"
    cp=load_checkpoint(parent);group=Group06(cp)
    old_path=read(LEGACY/f"C/{seed}/memory/package.json")["adapter"];adapter=load_adapter(old_path)
    members=[row for row in manifest()["episodes"] if row["source"]=="fixed-public"]
    if len(members)!=4:raise ValueError("Four locked validation histories required")
    episodes=[];actual=[]
    group.reset({i:read(Path(m["path"])/"metadata.json")["task_text"] for i,m in enumerate(members)})
    for m in members:
        a=arrays(seed,m,cp["limits"]);episodes.append(a)
        ep=Path(m["path"])
        actual.append({k:np.load(ep/(k+".npy"),mmap_mode="r") for k in "proprio previous_action t image_index image_t rgb depth depth_valid".split()})
    # Validate the cached input against online, original image/exposure/history preprocessing.
    errors=[]
    for tick in range(16):
        obs={i:raw_obs(a,tick) for i,a in enumerate(actual)}
        feats=group.observe(obs)
        for i,v in feats.items():errors.append(float(np.max(np.abs(episodes[i]["x"][tick]-v["causal"]))))
    if max(errors)>.0001:raise ValueError(("Online/cache mismatch",max(errors)))
    x=torch.zeros(16,1,episodes[0]["x"].shape[-1],device="cuda");hm=torch.zeros(1,16,96,device="cuda");hp=torch.zeros_like(hm)
    def infer():
        y,h=group.memory(x,hp)
        # The selected H9 ancestor encoded the wrist features and proprioception for both estimators.
        # The old 157-D estimator input omits the 96-D ten-frame embedding.
        old=torch.cat((x[:,:,:80],x[:,:,176:251],x[:,:,251:253]),-1)
        _,hh,z,_=adapter(old,hm)
        return group.memory.geometry(y[:,0]),z[:,0],h,hh
    graph=Graph(infer);maxlen=max(len(a["x"]) for a in episodes)
    inp=np.zeros((maxlen,16,1,x.shape[-1]),"f")
    for i,a in enumerate(episodes):inp[:len(a["x"]),i,0]=a["x"]
    inp=torch.as_tensor(inp,device="cuda")
    yh=torch.empty(maxlen,len(episodes),30,device="cuda")
    old=torch.empty_like(yh)
    for t in range(maxlen):
        x.copy_(inp[t]);pred,baseline,h,h0=graph.replay()
        yh[t].copy_(pred[:len(episodes)]);old[t].copy_(baseline[:len(episodes)])
        hp.copy_(h);hm.copy_(h0)
    yh=yh.cpu().numpy();old=old.cpu().numpy()
    rows=[];parts=[]
    for i,m in enumerate(members):
        a=episodes[i];n=len(a["x"]);y=a["aux"];mask=a["mask"]
        seen=(y[:,23]>.5);ix=a["ix"];first=np.flatnonzero(seen)
        rows.append(dict(member=m,decisions=n,exposures=int(len(np.unique(ix))),visible_exposures=len(np.unique(ix[seen])),
                         first_effective_exposure_s=float(a["t"][first[0]]) if len(first) else None))
        parts.append((np.abs(yh[:n,i,:23]-y[:,:23]).mean(-1),np.abs(old[:n,i,:23]-y[:,:23]).mean(-1),
                      seen,mask[:,24],y[:,24]*SCALES[24],a["stage"]))
    h0,b,seen,ever,age,stage=[np.concatenate(x) for x in zip(*parts)]
    strata={"all":np.ones(len(h0),bool),"visible":seen,"never_seen":~ever,"lost_lt1s":~seen&ever&(age<1),
            "lost_ge1s":~seen&ever&(age>=1)}
    strata.update({f"stage_{s}":stage==s for s in range(6)})
    scores={k:dict(rows=int(sel.sum()),H06_normalized_MAE=float(h0[sel].mean()) if sel.any() else None,
                          MM05_MEM_normalized_MAE=float(b[sel].mean()) if sel.any() else None) for k,sel in strata.items()}
    write(ROOT/f"A/fixed-histories/{seed}.json",dict(members=rows,membership_sha=signature(members),
          raw_inputs="same logged public va_pose histories, actor-only causal inputs",target="23 relative geometry/kinematic quantities, normalized by registered per-field scales",
          H06_sha=digest(parent),old_sha=digest(old_path),max_online_cache_delta=max(errors),strata=scores))
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--seed",type=int,required=True);evaluate(ap.parse_args().seed)

