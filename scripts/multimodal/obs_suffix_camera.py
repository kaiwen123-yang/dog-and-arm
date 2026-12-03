"""Match a settled physical handoff to a selected native wrist sensor without stepping physics."""
from pathlib import Path
import numpy as np
from scripts.multimodal.mm05_common import digest,signature,write
from scripts.multimodal.mm05_native import read_snapshot,write_snapshot
from scripts.multimodal.obs_budget import guard
from scripts.multimodal.obs_frames import episode_frames

def match(root,case,size):
    job=case["job"]
    result=case|dict(job=job|dict(size=size))
    if not case.get("snapshot") or int(job.get("size",128))==size:return result
    original=Path(case["snapshot"]);key=signature([str(original),digest(original),size])
    dest=root/"C/suffix-camera"/key;target=dest/"settled.pkl.zst"
    with guard(dest/"sensor.lock"):
        if not target.exists():
            s=read_snapshot(original);ep=original.parent/"episode"
            if not (ep/"metadata.json").exists():raise ValueError("Physical source and its exposure trace required for a sensor handoff")
            frames=episode_frames(root,ep,size);arr=s["arrays"];n=len(arr["image_t"])
            old_t=np.load(ep/"image_t.npy",mmap_mode="r")
            if not np.array_equal(np.asarray(arr["image_t"]),old_t[:n]):raise ValueError("Conditional exposure clock mismatch")
            for name,v in zip(("rgb","depth","depth_valid"),frames):arr[name]=[x.copy() for x in v[:n]]
            s["last_image"]=tuple(arr[name][-1] for name in ("rgb","depth","depth_valid"))
            obs=s["world"]["obs"]
            if obs.get("image") is not None:obs["image"]=s["last_image"]
            s["draw"]=s["draw"]|dict(size=size)
            write_snapshot(target,s)
            write(dest/"sensor.json",dict(original=str(original),target=str(target),native_size=size,exposures=n,
                  physical_state_unchanged=True,shadow_state_unchanged=True,physics_substeps_added=0))
    return result|dict(snapshot=str(target),original_sensor_snapshot=str(original))

