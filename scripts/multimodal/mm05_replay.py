"""Durable student-only Q shards and their bounded uniform sampler."""
from pathlib import Path
import numpy as np
import torch
from scripts.multimodal.mm05_common import *

FIELDS=("state","base","act","next","next_base","reward","discount","low_features150","next_low_features150")


def shard(dest,rows,ident,version,*,observer_sha=None,adapter_sha=None):
    dest=Path(dest);dest.mkdir(exist_ok=True,parents=True)
    if not rows or any(x["source"]!="student" or x["actuation_low_sha"]!=ident["actuation_low_sha"] for x in rows):
        raise ValueError("Q9 cannot admit a different actuation source")
    path=dest/"rows.npz"
    # Immutable shard-level keys apply to every row, including the physical/causal ABI.
    data={k:np.asarray([x[k] for x in rows]) for k in rows[0] if k not in ("source","actuation_low_sha")}
    with (dest/"rows.part").open("wb") as f:np.savez_compressed(f,**data)
    (dest/"rows.part").replace(path)
    write(dest/"identity.json",dict(identity=ident,source="student",behavior_sha=version,rows=len(rows),
         observer_sha=observer_sha if all(r.get("observed_valid",False) for r in rows) else None,adapter_sha=adapter_sha,
         terminal=int(data["terminated"].sum()),truncated=int(data["truncated"].sum()),substeps=int(data["substeps"].sum()),
         short_terminal=int(((data["substeps"]<10)&data["terminated"]).sum())))
    return path


class Replay:
    def __init__(self,identity,capacity=131072,adapter_sha=None):
        self.adapter_sha=adapter_sha
        self.ident=identity
        self.capacity=capacity;self.buffers={};self.paths=[];self.size=self.pos=0

    def append(self,path,remember=True):
        p=Path(path);meta=read(p.parent/"identity.json")
        if meta["source"]!="student" or any(meta["identity"][k]!=self.ident[k] for k in ("actuation_low_sha","encoder_sha","normalization_sha","action_map_sha","inference_protocol_sha")):
            raise ValueError(f"Q replay identity mismatch {p}")
        with np.load(p,allow_pickle=False) as f:
            n=len(f["state"])
            ix=(torch.arange(n,device="cuda")+self.pos)%self.capacity
            for k in FIELDS:
                source=k
                if self.adapter_sha is not None and k in ("base","next_base"):
                    if meta.get("observer_sha")==self.adapter_sha:source={"base":"observed_base","next_base":"observed_next_base"}[k]
                    elif meta.get("adapter_sha")!=self.adapter_sha:raise ValueError(f"Unverified memory representation in {path}")
                a=torch.as_tensor(f[source],device="cuda",dtype=torch.float32)
                if k not in self.buffers:self.buffers[k]=torch.empty((self.capacity,*a.shape[1:]),device="cuda")
                self.buffers[k][ix]=a
        self.pos=(self.pos+n)%self.capacity;self.size=min(self.size+n,self.capacity)
        if remember:
            self.paths.append(str(p))
            if len(self.paths)>self.capacity//256:self.paths.pop(0)

    def load(self,paths,end_pos=None):
        if end_pos is not None:
            stored=sum(read(Path(p).parent/"identity.json")["rows"] for p in paths)
            self.pos=(end_pos-stored)%self.capacity
        for p in paths:self.append(p)
        if end_pos is not None and self.pos!=end_pos:raise ValueError("Replay position mismatch")

    def batch(self,generator):
        i=torch.randint(self.size,(256,),generator=generator,device="cuda")
        return {k:v[i] for k,v in self.buffers.items()}
