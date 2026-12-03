"""Frozen MM06 physical-time reward. Per-substep risk comes from the original contact meter."""
from pathlib import Path
import numpy as np
from scripts.multimodal.mm05_common import read,write,digest

ROOT=Path("/root/autodl-tmp/mm06-20261203")
OLD=Path("/root/autodl-tmp/mm05-20261202")
TAU=40.
WEIGHTS={"position":.46,"heading":.23,"speed":.12,"yaw_rate":.10,"stage_geometry":.35}
RISK=np.asarray([.06,.04,.035,.025],np.float64)
RISK_NAMES=["net_door_force","tcp","unloaded","slip"]
def penalty(value,scale):
    return np.log1p(max(0.,float(value))/scale)
def potential(phase,xy,station,parking,heading,speed,yaw_rate,tcp,angle,goal):
    pos=np.linalg.norm(xy-(parking if phase>=10 else station))
    geometry=penalty(tcp,.005) if 2<=phase<=5 else 0.
    if phase in (4,5):geometry+=penalty(abs(goal-angle),2.)
    return -(WEIGHTS["position"]*penalty(pos,.02)+WEIGHTS["heading"]*penalty(heading,2.)
        +WEIGHTS["speed"]*penalty(speed,.005)+WEIGHTS["yaw_rate"]*penalty(yaw_rate,.5)
        +WEIGHTS["stage_geometry"]*geometry)
def risk_row(phase,net,tcp,supported,slip,cfg):
    return np.clip([(net/6.-.80)/.20 if 2<=phase<=6 else net/6.,
        (tcp/.005-.85)/.15 if phase in (4,5) else 0.,
        1-float(np.mean(supported)),slip/max(float(cfg["park_slip_limit_m_s"]),1e-6)],0.,1.)
def reward(start,end):
    n=int(end["steps"]-start["steps"])
    if not 1<=n<=10:raise ValueError(f"Invalid paid substep count {n}")
    dt=.002*n;disc=np.exp(-dt/TAU)
    terms=np.r_[2.*(end["phase"]-start["phase"]),8.*int(end["success"]),-4.*int(bool(end["failure"])),
        -.005*dt,disc*(0. if end["done"] else end["phi"])-start["phi"],-RISK*end["risk_s"]]
    return float(terms.sum()),float(0. if end["done"] else disc),terms.astype("f")

def calibration():
    """Bound unrecorded historical risk exactly by its clipped integral, never substitute finger force."""
    dest=ROOT/"C/reward-v2.json"
    if dest.exists():return read(dest)
    examples=[]
    def score(path,kind,start,stop,absorbed):
        ep=path/"episode"
        A=lambda n:np.load(ep/(n+".npy"),mmap_mode="r")
        meta=read(ep/"metadata.json");cfg=meta["physical_config"];goal=meta["target_deg"]
        row=read(path/"result.json");t=A("t");q=A("qpos");v=A("qvel");obj=A("object_state");phase=A("judge_phase")
        station=np.asarray(cfg["base_xyz_m"][:2]);sy=cfg["base_yaw_rad"]
        park=station-cfg["travel_m"]*np.array([np.cos(sy),np.sin(sy)])
        def phi(k,p):
            w,x,y,z=q[k,3:7];yaw=np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))
            heading=abs(np.rad2deg(np.arctan2(np.sin(yaw-sy),np.cos(yaw-sy))))
            rz=np.array([2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)])
            # object_state is hinge(rad), speed, handle minus TCP in the TCP frame.
            return potential(p,q[k,:2],station,park,heading,np.linalg.norm(v[k,:2]),abs(np.rad2deg(rz@v[k,3:6])),
                np.linalg.norm(obj[k,2:5]),np.rad2deg(obj[k,0]),goal)
        # Event-containing interval earns its bonus at that interval's start.
        n=len(phase);a=float(t[start]);b=float(t[stop]);pd=int(phase[stop]) if stop<n else len(row["events"])
        discount=lambda k:np.exp(-(t[k]-a)/TAU)
        dt=np.diff(t[start:stop+1]);weights=np.exp(-(t[start:stop]-a)/TAU)
        event_series=np.r_[phase[start:stop],pd]
        ev=float(weights@(2.*np.diff(event_series)));terminal=(8. if row["success"] else -4.)*weights[-1] if absorbed else 0.
        shaping=(0 if absorbed else discount(stop)*phi(stop,pd))-phi(start,int(phase[start]))
        time=-.005*float(weights@dt)
        upper=float(ev+terminal+shaping+time)
        lower=upper-float(RISK.sum()*(weights@dt))
        examples.append(dict(source=str(ep),kind=kind,interval=[int(start),int(stop)],seconds=b-a,events=ev,terminal=terminal,
            potential=shaping,time=time,discounted_return_bounds=[lower,upper],historical_substep_risk="bounded; unavailable on old writer"))
    for f in sorted((OLD/"D/bank").glob("*/episode/metadata.json")):
        parent=f.parent.parent;phase=np.load(f.parent/"judge_phase.npy",mmap_mode="r");score(parent,"teacher_success",0,len(phase),True)
        idx=np.flatnonzero(phase==5)
        if len(idx)>1:score(parent,"legal_hold",int(idx[0]),int(idx[-1]),False)
    used=set()
    for f in sorted((OLD/"D/main/M05-BC/1701/block2/episodes").glob("*/result.json")):
        row=read(f);failure=row["first_failure"] or {};key=failure.get("reason")
        if not key or key in used or not (f.parent/"episode/metadata.json").is_file():continue
        phase=np.load(f.parent/"episode/judge_phase.npy",mmap_mode="r")
        if row["origin"]=="frame0" and len(phase)>0:
            score(f.parent,"failure:"+key,0,len(phase),True);used.add(key)
    if not examples:raise ValueError("Missing historical calibration samples")
    full=[r for r in examples if r["kind"]=="teacher_success"];holds=[r for r in examples if r["kind"]=="legal_hold"]
    fail=[r for r in examples if r["kind"].startswith("failure:")]
    if not full or not holds or not fail:raise ValueError("Missing calibration class")
    result=dict(version="MM06-reward-v2",implementation_sha256=digest(__file__),tau_s=TAU,weights=WEIGHTS,
        risk_per_second=dict(zip(RISK_NAMES,RISK)),risk_channels="native per-solved-substep, clipped [0,1]",
        events=2,success_bonus=8,failure=-4,time_per_second=-.005,examples=examples,
        teacher_min_lower=min(x["discounted_return_bounds"][0] for x in full),
        failure_max_upper=max(x["discounted_return_bounds"][1] for x in fail),
        missing_old_risk="Intervals contain every possible recorded return; MM06 measures exact native substep risks.",
        revisions=0)
    result["teacher_above_failures_using_bounds"]=result["teacher_min_lower"]>result["failure_max_upper"]
    if not result["teacher_above_failures_using_bounds"]:raise ValueError("Physical-time return ranking failed")
    write(dest,result);return result

if __name__=="__main__":calibration()
