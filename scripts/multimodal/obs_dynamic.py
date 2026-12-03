"""Paired original-home same-analytic-low dynamic look trials. No formal/test draws."""
import argparse
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import mujoco as mj
from scripts.multimodal.obs_native import draw,prepare_plant,appearance
from scripts.multimodal.obs_teacher import run_case
from scripts.multimodal.obs_look import coverage
from scripts.multimodal.mm05_common import read,write

def evaluate(root,dest):
    ep=dest/"episode";row=read(dest/"result.json");job=row["draw"];m=prepare_plant(root,job["side"],job["goal"]);d=mj.MjData(m)
    from scripts.multimodal.collect_feasibility import teacher_config
    site=m.site(teacher_config(job["side"],job["goal"])["handle_site"]).id
    a=lambda key:np.load(ep/(key+".npy"),mmap_mode="r")
    t,st,idx=a("t"),a("image_t"),a("image_index")
    boundaries=np.searchsorted(t,st-1e-8);ph=a("judge_phase");q=a("qpos");depth,valid=a("depth"),a("depth_valid")
    view=[];stage=[];ages=[]
    ramp=2.0 if job["look"]=="look0" else 2.6
    ps=a("oracle");total=np.linalg.norm(ps[0,:2])
    for ix,k in enumerate(boundaries):
        if k>=len(t) or abs(t[k]-st[ix])>1.e-6:raise ValueError("No actual exposure pose")
        d.qpos[:]=q[k];mj.mj_kinematics(m,d);mj.mj_camlight(m,d)
        vals=coverage(m,d,job["side"],site,depth[ix],valid[ix]);view.append(vals)
        j=int(ph[min(k,len(ph)-1)]);err=np.linalg.norm(ps[min(k,len(ph)-1),:2])
        g="home" if k==0 else "raising" if st[ix]<ramp else ("approach_early" if err>.67*total else "approach_mid" if err>.33*total else "approach_late") if j==0 else "settle" if j==1 else "pregrasp"
        stage.append(g);ages.append(float(t[k]-st[ix]))
    stats={}
    for seg in ("home","raising","approach_early","approach_mid","approach_late","settle","pregrasp"):
        data=[v for v,g in zip(view,stage) if g==seg]
        gap=peak=0
        for v in data:
            gap=0 if v["partial_grip_visible"] else gap+1;peak=max(gap,peak)
        stats[seg]=dict(frames=len(data),center=sum(v["center_visible"] for v in data),partial_grip=sum(v["partial_grip_visible"] for v in data),
                       mean_depth_valid=float(np.mean([v["depth_valid_fraction"] for v in data])) if data else None,max_unseen_s=peak*.1)
    oldages=t-st[idx]
    return dict(path=str(dest),case=job["id"],side=job["side"],look=job["look"],goal=job["goal"],pose=job["perturbation"],panel_rgb=job["panel_rgb"],
                events=row["ordered_event_count"],terminal=row["first_failure"],shadow_failure=row["shadow_failure"],missing_support_s=row["missing_support_s"],
                largest_exposure_age_s=float(np.max(oldages)),substeps=row["paid_substeps"],stats=stats)
def full_dev(args):
    root,index,selected=args
    job=draw("development",index)|dict(id=f"A-full-dev{index:03d}",role="teacher",method="A-engineering-development-only",look=selected,size=128)
    dest=root/"A/full-development"/job["id"]
    run_case(root,job,dest,"teacher")
    return evaluate(root,dest)

def case(args):
    root,index,name=args
    job=draw("development",index)|dict(id=f"A-{name}-dev{index:03d}",role="prefix",method="A-engineering-analytic-prefix",look=name,prefix_phase=3,size=128)
    dest=root/"A/prefixes"/job["id"];run_case(root,job,dest,"prefix");return evaluate(root,dest)
def dynamic(root,width,part):
    root=Path(root);scope=root/"A"
    if part=="select":
        pairs=[(root,i,n) for n in ("look0","look1") for i in range(4)]
        with ProcessPoolExecutor(max_workers=width,mp_context=mp.get_context("spawn")) as pool:rows=list(pool.map(case,pairs))
        def score(name):
            aa=[r for r in rows if r["look"]==name]
            return (min(sum(r["events"]>=2 for r in aa if r["side"]==side) for side in ("pull","push")),
                sum(r["events"]>=3 for r in aa),sum(r["stats"][s]["partial_grip"] for r in aa for s in ("approach_early","approach_mid","approach_late","settle")),
                    -sum(r["missing_support_s"] for r in aa))
        selected=max(("look0","look1"),key=score)
        data=[r for r in rows if r["look"]==selected]
        passes=all(any(r["side"]==side and r["events"]>=2 and all(r["stats"][s]["partial_grip"]>0 for s in ("approach_early","approach_mid","approach_late","settle")) for r in data) for side in ("pull","push"))
        write(scope/"selection.json",dict(selected=selected,dynamic_passed=passes,candidate_scores={k:score(k) for k in ("look0","look1")},cases=rows,
                          original_physics=True,formal_test_opened=False,meaning="Registration engineering visibility and paired-prefix outcomes; not the station estimator gate"))
    elif part=="full-development":
        selected=read(scope/"selection.json")["selected"]
        with ProcessPoolExecutor(max_workers=width,mp_context=mp.get_context("spawn")) as pool:
            rows=list(pool.map(full_dev,[(root,i,selected) for i in range(8)]))
        write(scope/"dev-full.json",dict(cases=rows,engineering_only=True,draws=list(range(8))))
    elif part=="development":
        selected=read(scope/"selection.json")["selected"]
        # First four histories already exist and carry the same stable identity.
        with ProcessPoolExecutor(max_workers=width,mp_context=mp.get_context("spawn")) as pool:
            rows=list(pool.map(case,[(root,i,selected) for i in range(24)]))
        write(scope/"dev-members.json",dict(selected=selected,cases=rows,draws=list(range(24)),same_histories_all_configs=True))
    else:
        with ProcessPoolExecutor(max_workers=width,mp_context=mp.get_context("spawn")) as pool:
            rows=list(pool.map(case,[(root,i,"oldpulse") for i in range(4)]))
        write(scope/"old-look-pairs.json",dict(cases=rows,matched_draws=list(range(4)),low="same analytic low"))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--root",required=True,type=Path);p.add_argument("--stage",required=True);p.add_argument("--workers",type=int,default=4)
    args=p.parse_args();dynamic(args.root,args.workers,args.stage)

