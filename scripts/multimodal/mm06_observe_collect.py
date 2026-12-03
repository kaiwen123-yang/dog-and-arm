"""Registered native P6 data, with a real wrist look and untouched frame-zero home."""
import argparse
import fcntl
import itertools
import os
from pathlib import Path
import numpy as np
import mujoco as mj
from scripts.multimodal import mm05_native as native
from scripts.multimodal.mm05_common import TRAIN, TASKS, read, write

ROOT = Path("/root/autodl-tmp/mm06-20261203")
BASE = ROOT / "D/teacher"
NATIVE = str(Path(__file__).resolve().parents[2]/".venv/bin/python")
CASES = list(itertools.product(range(4), TRAIN, TASKS))

def visibility(world, data):
    cam = world.m.camera("wrist_rgbd").id
    pos = data.cam_xpos[cam]
    target = data.site_xpos[world.j.handle]
    ray = target-pos
    xyz = ray @ data.cam_xmat[cam].reshape(3,3)
    hit = np.full(1,-1,np.int32)
    distance = mj.mj_ray(world.m, data, pos, ray / max(np.linalg.norm(ray), 1e-9), None, 1, int(world.m.cam_bodyid[cam]), hit)
    return dict(forward_m=float(-xyz[2]), angular_error=float(np.arctan2(np.linalg.norm(xyz[:2]),-xyz[2])),
                ray_length_m=float(distance), handle_distance_m=float(np.linalg.norm(ray)), hit_geom=int(hit[0]))

def inspect_look(world):
    """Screen two signed joint-5 offsets in kinematics, never mutate simulator state."""
    m=world.m
    jid=world.writer.mapping.q[20]
    home=world.d.qpos.copy()
    def pairs(d):
        return {tuple(sorted((c.geom1,c.geom2))) for c in d.contact if c.dist<-.0001}
    base_data=mj.MjData(m);base_data.qpos[:]=home;mj.mj_forward(m,base_data)
    initial=pairs(base_data)
    candidates=[]
    for shift in (-.20,.20):
        poses=[]
        for u in (.25,.5,.75,1.):
            d=mj.MjData(m);d.qpos[:]=home;d.qpos[jid]+=shift*u;mj.mj_forward(m,d)
            within=abs((d.qpos[jid]-world.writer.mapping.offset[20])/world.writer.mapping.scale[20])<=1
            poses.append(dict(fraction=u,legal=bool(within and not(pairs(d)-initial)),**visibility(world,d)))
        candidates.append(dict(shift_rad=shift,sweep=poses,legal=all(p["legal"] for p in poses)))
    legal=[p for p in candidates if p["legal"]]
    best=min(legal,key=lambda p:(p["sweep"][-1]["angular_error"],abs(p["sweep"][-1]["ray_length_m"]-p["sweep"][-1]["handle_distance_m"]))) if legal else None
    return dict(candidates=candidates,selected_shift_rad=best["shift_rad"] if best else 0.,frame0=visibility(world,base_data))

def run(index):
    variant,scene,(side,goal)=CASES[index]
    dest=BASE/f"{index:02d}-{scene}-{side}{goal}-v{variant}"
    dest.mkdir(parents=True,exist_ok=True)
    with (dest/"lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if (dest/"result.json").is_file():return
        if (dest/"reservation.json").exists():
            raise RuntimeError(f"Interrupted native attempt {dest}; counted, never silently replayed")
        native.ROOT=ROOT
        world=native.World(dict(scene=scene,side=side,goal=goal,role="teacher",method="MM06-P6-wrist-look",id=dest.name))
        obs=world.observe()
        look=inspect_look(world)
        write(dest/"look.json",look)
        write(dest/"reservation.json",dict(id=index,full_episode_slot=index+1,physics_substep_cap=100000,source="engineering teacher",variant=variant))
        world.writer.meta.update(source="teacher",source_policy="MM06-P6-wrist-look",mm06_teacher_variant=variant,
                                 mm06_training_only=True)
        amplitude=(.55,1.,.75,1.)[variant]*look["selected_shift_rad"]
        onset=(0,8,17,29)[variant]; duration=(70,95,110,140)[variant]
        while not obs["done"] and world.j.steps<100000:
            tick=world.ticks
            u=(tick-onset)/duration
            physical=world.teacher.original_boundary_label.raw.copy()
            if 0.<u<1. and obs["phase"]==0:
                physical[20]=np.clip(physical[20]+amplitude*np.sin(np.pi*u)**2/world.writer.mapping.scale[20],-1.,1.)
                world.teacher.original_boundary_label.raw[20]=physical[20]
                # The wrist look is the commanded teacher target on this row.
                world.last_label.target[20]=physical[20]
            obs=world.step(None)
            if world.ticks%128==0:
                write(dest/"progress.json",dict(decisions=world.ticks,substeps=world.j.steps))
        world.finish(dest,True,True)
        write(dest/"provenance.json",dict(frame0=True,full_physics=True,action="original P6 base; physical wrist pulse; original task after pulse",student_decisions=0))
        from scripts.multimodal.mm04_de_native import close_resident_wrists
        close_resident_wrists()
        print(dest,world.j.steps,flush=True)

def dispatch():
    import subprocess,sys
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=6) as pool:
        def child(i):
            subprocess.run([NATIVE,"-u","-m","scripts.multimodal.mm06_observe_collect","--case",str(i)],check=True)
        list(pool.map(child,range(len(CASES))))
    write(BASE/"ready.json",dict(episodes=[str(p.parent/"episode") for p in sorted(BASE.glob("*/result.json"))],
        count=len(list(BASE.glob("*/result.json"))),registered=48))
if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--case",type=int)
    a=parser.parse_args()
    dispatch() if a.case is None else run(a.case)
