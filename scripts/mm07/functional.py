"""Parallel original and calibrated development predicates on separately paid exact native replays."""
from pathlib import Path
import time
import numpy as np
from scripts.mm07.common import ROOT,TASKS,REG,read,write,digest,now
from scripts.mm07.native import clock_only
from scripts.mm07.snapshots import read_state
from scripts.mm07 import budget
from scripts.multimodal.obs_native import World
from learning.multimodal.judge import DoorTaskJudge
from scripts.multimodal.correction_teacher import restore_physics

def score(case,crit):
    dest=ROOT/"development_criterion/paired"/(case.parent.relative_to(ROOT/"runs"))/"score.json"
    if dest.exists():return read(dest)
    r=read(case);task=TASKS.index((r["side"],r["goal"]));domain=read(crit["domains"][task]);entry=read(ROOT/f"development_criterion/{task}/static.json")
    ep=case.parent/"episode";cmd=np.load(ep/"high9_requested.npy",mmap_mode="r");orig=np.load(ep/"qpos.npy",mmap_mode="r")
    w=World(ROOT,r["draw"]);clock_only(w);dev=DoorTaskJudge(w.m,w.cfg,r["side"],r["goal"])
    s=read_state(entry["parent"])["native"];d0=restore_physics(w.m,s["physics"]);b=w.m.body("m1_base_link").id
    y0=np.arctan2(d0.xmat[b][3],d0.xmat[b][0]);center=d0.qpos[:2].copy();arm0=np.asarray(entry["initial_arm"])
    points=[(np.asarray(p["offset"]),np.asarray(p["samples"])) for p in domain["points"]];scale=np.array(domain["cell_scale_m_m_deg"])/2
    old=w.j.observe;unknown=known=0;best_margin=None
    def observed(d,q,v,*args,**kw):
        nonlocal unknown,known,best_margin
        contact=old(d,q,v,*args,**kw)
        if dev.failure or dev.passed:return contact
        if dev.i<10:
            quat=q[3:7];a,x,y,z=quat;yaw=np.arctan2(2*(a*z+x*y),1-2*(y*y+z*z))
            off=np.r_[q[:2]-center,np.rad2deg(np.arctan2(np.sin(yaw-y0),np.cos(yaw-y0)))]
            accepted=False
            for pt,state in points:
                margin=float(1-np.max(abs((off-pt)/scale)))
                if margin<=0:continue
                if dev.i<2:arms=np.asarray([arm0])
                else:
                    if not len(state):continue
                    near=state[(state[:,0]==dev.i)&(abs(state[:,1]-q[dev.hinge.qposadr.item()])<=np.deg2rad(.5))]
                    if not len(near):continue
                    arms=near[:,2:]
                arm=q[dev.arm_q]
                # Only use the observed joint envelope; zero-width axes do not permit extrapolation.
                if np.all(arm>=arms.min(0)-1e-8) and np.all(arm<=arms.max(0)+1e-8):
                    accepted=True;best_margin=margin if best_margin is None else min(best_margin,margin);break
            if accepted:known+=1;dev.station=q[:2].copy();dev.yaw=yaw
            else:unknown+=1;dev.station=w.j.station.copy();dev.yaw=w.j.yaw
        else:dev.station=w.j.station.copy();dev.yaw=w.j.yaw
        dev.observe(d,q,v,contact=contact);return contact
    w.j.observe=observed;tx=budget.begin(str(dest),"physical_criterion_and_contact");n=sub=room=0;partial=False
    try:
        o=w.observe();gap=0.
        for k,action in enumerate(cmd):
            if o["done"]:break
            if not room:room=budget.reserve(tx,min(128,len(cmd)-k),n,sub);n=sub=0
            if not room:break
            st=w.j.steps;partial=True;o=w.step(action,source="student");partial=False;n+=1;sub+=w.j.steps-st;room-=1
            gap=max(gap,float(np.max(abs(w.d.qpos-orig[k+1]))))
        eq=(w.tick==len(cmd) and gap<1.e-6 and w.j.result()["events"]==r["events"] and w.j.failure==r["first_failure"])
        result=dict(at=now(),source=str(case),origin=r["origin"],criterion_sha=crit["sha"],formal_success=r["success"],
            formal_first_failure=r["first_failure"],exact_formal_events_and_terminal=eq,max_qpos_difference=gap,
            dev_functional_success=bool(dev.passed) if eq and not unknown else None,dev_events=dev.events if eq else None,
            calibrated_ticks=known,unknown_ticks=unknown,capture_margin_min=best_margin,physics_steps=w.j.steps,
            progress_source="original formal + shadow P6; parallel development monitor; no post-failure continuation",force_quality_limit_N=6)
        write(dest,result);budget.close(tx,n,sub,"done" if eq else "rejected",str(dest),True);tx=None;return result
    except BaseException as e:
        if tx is not None:budget.close(tx,n,sub,"failed",repr(e),False,int(partial))
        raise
    finally:w.close()
def main():
    # Wait for a measured and frozen region, then evaluate all four tasks at common source identities.
    path=ROOT/"development_criterion/criterion.json"
    while not path.exists():
        if (ROOT/"STOP").exists():return
        time.sleep(15)
    crit=read(path);res=[]
    for f in "ABC":
        for i in range(32):
            case=ROOT/f"runs/panels/{f}/1701/u16384/fast/{i:04}/result.json"
            if case.exists():
                r=score(case,crit);res.append(r)
                write(ROOT/"gates/development-criterion-interpretation.json",dict(at=now(),criterion=crit["sha"],paired=len(res),
                      known_denominator=sum(v["dev_functional_success"] is not None for v in res),cases=res,formal_backend=REG["formal"]["backend"]))
if __name__=="__main__":main()
