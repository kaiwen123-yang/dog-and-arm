"""Bitwise H06 history/reference recovery on sixteen existing recorded observation sequences."""
from pathlib import Path
import numpy as np
from scripts.multimodal.mm05_common import digest,read,write
from scripts.multimodal.mm05_data import raw_obs
from scripts.multimodal.mm06_features import ROOT,manifest
from scripts.multimodal.mm06_policy import Group06

def main():
    checkpoint=ROOT/"H06-common/1701/half1.pt"
    rows=[m for m in manifest()["episodes"] if m["source"]=="P6-active-look"][:16]
    episodes=[Path(m["path"]) for m in rows]
    arr=[{k:np.load(p/(k+".npy"),mmap_mode="r") for k in "proprio previous_action image_index image_t t rgb depth depth_valid".split()} for p in episodes]
    g=Group06(checkpoint)
    g.reset({i:read(p/"metadata.json")["task_text"] for i,p in enumerate(episodes)})
    anchor=96
    for j in range(anchor):g.observe({i:raw_obs(a,j) for i,a in enumerate(arr)})
    snapshot=g.capture()
    def suffix():
        trace=[]
        for j in range(anchor,anchor+16):
            feat=g.observe({i:raw_obs(a,j) for i,a in enumerate(arr)})
            trace.append(np.stack([np.concatenate([v[k].ravel() for k in ("state","executor","proposal","act","action","conflict","constraint_relaxation")]) for v in feat.values()]))
        return np.stack(trace)
    before=suffix();g.restore(snapshot);after=suffix()
    delta=np.abs(before-after).max(axis=(0,2))
    record=dict(checkpoint=str(checkpoint),checkpoint_sha256=digest(checkpoint),anchor_tick=anchor,suffix_controls=16,
                new_native_integration_steps=0,padded_width=16,fields=["GRU history","execution interval","proposal","applied high","23 channels","constraint conflict and slack"],
                rows=[dict(path=str(p),max_abs_delta=float(x),bitwise_equal=bool(np.array_equal(before[:,k],after[:,k]))) for k,(p,x) in enumerate(zip(episodes,delta))])
    write(ROOT/"B/interface/learned-history-restore.json",record)
    if not np.array_equal(before,after):raise ValueError("H06 restored trajectory differs")
if __name__=="__main__":main()

