"""Reuse only bitwise verified D54 wrist exposures at the same training-prefix state."""
import argparse
from collections import defaultdict
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import struct
import time

import mujoco
import numpy as np

from learning.multimodal import sensors
from scripts.multimodal.mm03_plant import signature,verified_file
from scripts.multimodal.mm03_launch import read,write


@lru_cache(maxsize=1)
def renderer_identity():
    driver=Path("/proc/driver/nvidia/version")
    parts=[Path(sensors.__file__).read_bytes(),mujoco.__version__.encode(),os.uname().nodename.encode(),
           driver.read_bytes() if driver.exists() else b"",repr((sensors.SIZE,sensors.DEPTH_RANGE_M)).encode()]
    return hashlib.sha256(b"\0".join(parts)).hexdigest()


def scene_key(compiled,cfg,panel):
    return signature([renderer_identity(),Path(compiled).name,signature(cfg),panel])


def state_key(t,q,v):
    return struct.pack("<d",t)+q.tobytes()+v.tobytes()


class Exposures:
    def __init__(self,folder):
        states=np.load(folder/"states.npy",mmap_mode="r")
        self.rows={row.tobytes():i for i,row in enumerate(states)}
        self.images=[np.load(folder/(k+".npy"),mmap_mode="r") for k in ("rgb","depth","depth_valid")]

    def lookup(self,t,q,v):
        row=self.rows.get(state_key(t,q,v))
        if row is not None:
            return tuple(a[row] for a in self.images)
        return None


@lru_cache(maxsize=16)
def load(folder):
    return Exposures(folder) if (folder/"verified.json").is_file() else None


def build(root):
    from scripts.multimodal.mm02_physics import scenes
    from scripts.multimodal.collect_feasibility import teacher_config
    bank=root/"resources/prefix-camera-v1"
    bank.mkdir(parents=True,exist_ok=True)
    catalog=scenes()
    groups=defaultdict(list)
    for m in sorted(root.glob("D/*/*/seed*/block*/episodes/*/episode/metadata.json")):
        meta=read(m)
        if meta["source"]=="prefix" and meta["split"]=="train" and meta["scene_id"].startswith("tr_"):
            groups[(meta["scene_id"],meta["side"],meta["target_deg"])].append((m.parent,meta))
    reports=[]
    for (scene,side,goal),members in groups.items():
        settings=catalog[scene]
        cfg=teacher_config(side,goal,settings)
        compiled=verified_file(root/"B/collector-cache",settings,side,goal,cfg)
        if not compiled:continue
        dest=bank/scene_key(compiled,cfg,settings.get("panel_rgb"))
        if dest.exists():
            reports.append(read(dest/"verified.json"))
            continue
        model=mujoco.MjModel.from_binary_path(str(compiled))
        wrist=sensors.RobotSensors(model,cfg["handle_site"],settings.get("panel_rgb"))
        known={};pixels=[];states=[];duplicates=0
        render_s=0.
        try:
            for ep,meta in members:
                if signature(meta["physical_config"])!=signature(cfg) or meta["panel_rgb"]!=settings.get("panel_rgb"):
                    continue
                def array(name):
                    return np.load(ep/(name+".npy"),mmap_mode="r")
                times,exposures,q,v,source,rgb,depth,valid=map(array,("t","image_t","qpos","qvel","execution_source","rgb","depth","depth_valid"))
                for j,i in enumerate(np.searchsorted(times,exposures)):
                    if i>=len(source) or source[i]!=1:break
                    if times[i]!=exposures[j]:raise ValueError(f"Unmatched exposure at {ep}:{j}")
                    key=state_key(times[i],q[i],v[i])
                    frame=(rgb[j],depth[j],valid[j])
                    if key in known:
                        expected=pixels[known[key]]
                        duplicates+=1
                    else:
                        start=time.perf_counter()
                        expected=wrist.image(q[i],v[i])
                        render_s+=time.perf_counter()-start
                        known[key]=len(states)
                        states.append(np.frombuffer(key,dtype="u1"))
                        pixels.append(expected)
                    if any(not np.array_equal(a,b) for a,b in zip(expected,frame)):
                        raise ValueError(f"Renderer or source mismatch at {ep}:{j}; group not published")
        finally:wrist.close()
        if not states:continue
        tmp=bank/(dest.name+f".{os.getpid()}.building")
        tmp.mkdir()
        np.save(tmp/"states.npy",np.stack(states))
        for name,col in zip(("rgb","depth","depth_valid"),zip(*pixels)):
            np.save(tmp/(name+".npy"),np.stack(col))
        record=dict(scene=scene,side=side,goal=goal,verified=len(states),identical_duplicate_frames=duplicates,
                    source_episodes=len(members),cold_and_warm_render_seconds=render_s,model=compiled.name,
                    renderer=renderer_identity(),integration_steps=0)
        write(tmp/"verified.json",record)
        tmp.rename(dest);reports.append(record)
    write(bank/"index.json",dict(groups=reports,verified=sum(x["verified"] for x in reports),
          duplicate_frames=sum(x["identical_duplicate_frames"] for x in reports),integration_steps=0))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--root",type=Path,required=True)
    build(p.parse_args().root)
