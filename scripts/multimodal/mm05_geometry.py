"""Compare retained observable estimates against public-only native geometry labels."""
from pathlib import Path
import numpy as np
from scripts.multimodal.mm05_common import read
from scripts.multimodal.mm05_cases import package
from scripts.multimodal.mm05_data import raw_obs
from scripts.multimodal.mm04_c_targets import labels,SCALES,target_file


def errors(pkg,folder,rows):
    group,_=package(pkg);records=[]
    where=Path(folder)/"public-labels"
    for i,row in enumerate(rows):
        ep=Path(folder)/f"{i:03d}/episode";labels(where,ep,public_evaluation=True)
        with np.load(target_file(where,ep)) as f:
            y=f["targets"];mask=f["mask"]
        arr={k:np.load(ep/(k+".npy"),mmap_mode="r") for k in "proprio previous_action image_index image_t t rgb depth depth_valid".split()}
        meta=read(ep/"metadata.json");group.reset({0:meta["task_text"]})
        for t in range(len(y)):
            obs=raw_obs(arr,t)
            if group.adapter.kind=="oracle": obs["oracle"]=y[t,:23]
            group.observe({0:obs})
            z=group.last_geom[0,0].cpu().numpy()*SCALES
            err=np.mean(np.abs((z[:23]-y[t,:23])/np.array(SCALES[:23])))
            records.append((float(err),bool(y[t,23]),float(y[t,24]),bool(mask[t,24]),row["ordered_event_count"]))
    a=np.array(records)
    def mean(mask):
        return dict(rows=int(mask.sum()),relative_error=float(a[mask,0].mean()) if mask.any() else None)
    return dict(relative_error=float(a[:,0].mean()),visible=mean(a[:,1]>0),out_of_view=mean(a[:,1]==0),
        never_seen=mean(a[:,3]==0),last_seen_over_1s=mean((a[:,3]>0)&(a[:,2]>1)),
        by_completed_events={str(int(n)):mean(a[:,4]==n) for n in np.unique(a[:,4])})
