"""Appearance-matched native wrist rendering and label-only view geometry on recorded poses."""
from pathlib import Path
import fcntl
import os
import numpy as np
import mujoco as mj
from scripts.multimodal.mm05_common import digest,read,write,signature
from scripts.multimodal.obs_native import prepare_plant,appearance
from scripts.multimodal.obs_look import WristSensors,coverage,project_points,grip_points
from scripts.multimodal.collect_feasibility import teacher_config

def render_cache(root,ep,size,alternate=None):
    ep=Path(ep);m=read(ep/"metadata.json");job=m["draw"]
    if job["split"] not in ("train","development"):raise ValueError("Training/development render ABI only")
    variant=job if alternate is None else job|{k:alternate[k] for k in ("panel_rgb","floor_rgb","floor_seed","light")}
    # Same native integration. Only appearance may change within its own partition.
    if alternate and alternate["split"]!=job["split"]:raise ValueError("Cross-partition counterfactual")
    key=signature([str(ep),digest(ep/"metadata.json"),variant,size,"OBS-wrist-render-1"])
    dest=Path(root)/"A/renders"/key;dest.mkdir(exist_ok=True,parents=True);names=("rgb","depth","depth_valid")
    with (dest/"build.lock").open("a") as guard:
        fcntl.flock(guard,fcntl.LOCK_EX)
        if not (dest/"ready.json").exists():
            stamps=np.load(ep/"image_t.npy",mmap_mode="r");t=np.load(ep/"t.npy",mmap_mode="r")
            at=np.searchsorted(t,stamps-1e-8);q=np.load(ep/"qpos.npy",mmap_mode="r");vel=np.load(ep/"qvel.npy",mmap_mode="r")
            if np.max(abs(t[at]-stamps))>1e-6:raise ValueError("Missing exposure state")
            plant=prepare_plant(Path(root),job["side"],job["goal"]);appearance(plant,variant)
            site=teacher_config(job["side"],job["goal"])["handle_site"];sensor=WristSensors(plant,site,None,size)
            if size==int(job["size"]) and alternate is None:
                output=[np.load(ep/(k+".npy"),mmap_mode="r") for k in names]
                replay=False
            else:
                output=[np.lib.format.open_memmap(dest/(k+".part"),mode="w+",dtype=dtype,shape=shape)
                        for k,dtype,shape in zip(names,("u1","f4","?"),((len(at),size,size,3),(len(at),size,size),(len(at),size,size)))]
                replay=True
            truth=[];views=[];grip=plant.geom("door_single_"+("front" if job["side"]=="pull" else "back")+"_handle_grip").id;body=plant.body("m1_base_link").id
            for i,j in enumerate(at):
                if replay:
                    rgb,z,valid=sensor.image(q[j],vel[j])
                    for item,value in zip(output,(rgb,z,valid)):item[i]=value
                else:
                    _,z,valid=(v[i] for v in output)
                    sensor.scratch.qpos[:]=q[j];mj.mj_kinematics(plant,sensor.scratch);mj.mj_camlight(plant,sensor.scratch)
                d=sensor.scratch;metric=coverage(plant,d,job["side"],sensor.handle,z,valid)
                axis=d.geom_xmat[grip].reshape(3,3)[:,2]@d.xmat[body].reshape(3,3)
                views.append([metric["center_visible"],metric["partial_grip_visible"],metric["depth_valid_fraction"],*metric["center_uv"]])
                truth.append(axis)
            sensor.close()
            if replay:
                for k,v in zip(names,output):v.flush();(dest/(k+".part")).replace(dest/(k+".npy"))
            with (dest/"labels.part").open("wb") as f:np.savez(f,rows=at,axis=truth,view=views)
            (dest/"labels.part").replace(dest/"labels.npz")
            write(dest/"ready.json",dict(native_size=size,source=str(ep),renders=len(at) if replay else 0,physics_steps=0,native_original=not replay,variant=variant))
    return dest,ep if read(dest/"ready.json")["native_original"] else dest
def episode_frames(root,episode_dir,resolution):
    ep=Path(episode_dir)
    meta=read(ep/"metadata.json")
    raw=ep if int(meta["draw"]["size"])==resolution else render_cache(root,ep,resolution)[1]
    return tuple(np.load(raw/(k+".npy"),mmap_mode="r") for k in ("rgb","depth","depth_valid"))

