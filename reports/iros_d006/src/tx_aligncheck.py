"""D006 alignment and force-chain verification on sealed raw development traces.

Run after env.sh: python -B "$G/src/tx_aligncheck.py" 18aligned [phase]
Arguments: wave name, job, job:id, or a job prefix (for example phase).
No arguments selects 18aligned. Matching archived gatedXX jobs are reused.
"""
from collections import defaultdict
import json
import os
from pathlib import Path
import re
import sys

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from n6_check import G, load, read, sha
from tx_proof import fade, first, peak
from tx_regcheck import pair, replay, kernel
from effort_proxy import tcp_jacobian


def tool_x_mm(a,k,task):
    # Before the current estimator update, use only the previous measured station residual,
    # current projected gravity and the current encoders, in fixed P6 station coordinates.
    assert k>0
    est = a["control"][k-1,8:15]
    p = a["sensor"][k,:52]
    up = -p[46:49].astype(float)
    up /= np.linalg.norm(up)
    forward = np.array([1.,0.,0.])-up[0]*up
    forward /= np.linalg.norm(forward)
    level = np.stack([forward,np.cross(up,forward),up])
    station,theta = ((.60,.30),45.) if task.startswith("pull") else ((1.935,0.),95.)
    R = Rotation.from_rotvec([0.,0.,np.deg2rad(theta)-np.arctan2(est[2],est[3])]).as_matrix() @ level
    origin = station-np.linalg.solve(R[:2,:2].T,est[:2])
    hand = tcp_jacobian(p[16:22])[0]
    return float(1000.*(origin[0]+R[0]@hand-1.405))


def observe_alignment(a,r,z):
    h,c = a["aux"],a["control"]
    info = r["detail"]
    t = c[:,2]-info["begin4"]
    start = r["origin"]//10
    ticks = np.arange(len(t))
    assert np.array_equal(h[:,0],t)
    where = (ticks>=start)
    k = first(where & (t==-119))
    x = None if k is None else float(c[k-1,8])
    calibrated = h.shape[1]>=48
    trim = np.zeros(len(t))
    expected = np.zeros((len(t),3))
    errors = {}
    if calibrated:
        if k is not None:
            assert k>0
            assert info["pre_x"] is not None
            errors["x_estimate_m"] = abs(float(info["pre_x"])-x)
            trim[k:] = fade((x-z.get("dead",.00045))/.0021)
        assert abs(trim[-1]-info["trim"])<1.e-10
        envelope = trim*fade((t+118)/18)*fade((z.get("pre_end",-44)-t)/18)
        expected = envelope[:,None]*[z.get("pre_v",0.),z.get("pre_z",0.),z.get("pre_pitch",0.)]
        errors["trim"] = peak(h[:,44]-trim)
        errors["trim_vector"] = peak(h[:,45:48]-expected)
        active = (envelope>0)&(c[:,6]==0)
        first_enable = first(active)
        assert info["first_pre"]==(None if first_enable is None else int(t[first_enable]))
        # Before closure the base references are nominally zero. Verify actual receipt,
        # not merely the reported gate. A disabled component may have a nonzero gate.
        if active.any():
            errors["issued_vx"] = peak(a["applied"][active,0]-expected[active,0].astype("f"))
            errors["issued_pose"] = peak(a["low"][active,:2]-expected[active,1:])
    ix = first(where & (t==-100))
    if ix is not None and h.shape[1]>=44:
        key = tool_x_mm(a,ix,r["task"])
        depth = float(np.clip((z.get("target",2.)-key)*z.get("depth_gain",1.),0,z.get("max_depth",1.45)))
        errors["projected_hand_mm"] = peak(h[ix:,42]-key)
        errors["depth_adjustment_mm"] = peak(h[ix:,43]-depth)
    else:
        key,depth=None,None
    filt = first((t==12)&where)
    light = None
    if filt is not None:
        sample = np.flatnonzero(where & (t>=-10)&(ticks<filt))[-5:]
        assert len(sample)==5
        light = float(1.-fade((np.median(h[sample,4])-.5)/.65))
        errors["light"] = abs(light-info["light"])
    turn = first((t==48)&where)
    if z.get("scheduled_pose"):
        end = info["begin6"]-info["begin4"]
        raw = (fade((t-31)/55)*fade((min(end-55,235)-t)/55))[:,None]*[z["height"],z["pitch"]]
        sequence = np.zeros_like(raw)
        for j in range(start,len(raw)):
            sequence[j] = sequence[j-1]+np.clip(raw[j]-sequence[j-1],-z["smooth"],z["smooth"])
        errors["timed_pose"] = peak(sequence + expected[:,1:] - a["low"][:,:2])
    if z.get("delayed_yaw") and turn is not None:
        assert info["turn_applied"] == bool(light<.5)
    measured_first = first((expected!=0).any(1)&(c[:,6]==0))
    return dict(verified=bool(max(errors.values(),default=0.)<1.e-6),errors=errors,
        trim_controller=calibrated, trigger_tick=k, previous_estimate_x_mm=x*1000 if x is not None else None,
        trim=float(trim[-1]), enabled_template_t=info.get("first_pre"),
        first_trim_target=measured_first,
        first_trim_target_t=int(t[measured_first]) if measured_first is not None else None,
        peak_target=abs(expected).max(0).tolist(), commanded_trim_dx_mm=float(expected[:,0].sum()*20.),
        x100_mm=key, depth_adjustment_mm=depth, light=light, yaw_enabled=info.get("turn_applied"))


def inspect(label,loaded,wave):
    m,r,a = loaded
    cfg = effective(r)
    route = r["detail"]["route6"]
    chain = replay(a,dict(r,cfg=cfg))
    if route=="axial":
        # Shape updates peak_acc only inside the opening segment, immediately
        # before Regulator replaces the current increment. Preserve both values.
        h = a["aux"]
        detail = r["detail"]
        prior = np.r_[0.,h[:-1,28]]
        axis = tcp_jacobian(a["sensor"][:-1,16:22].astype(float))[2][:,:,-1]
        primary = np.r_[0.,(h[1:,1:4]*axis).sum(1)]
        eligible = (h[:,0]>0)&(h[:,0]<detail["begin6"]-detail["begin4"])
        interim = max(0.,float(np.max((prior+kernel(primary))[eligible],initial=0.)))
        chain["errors"]["report_interim"] = abs(detail["peak_mm"]-interim)
        chain["verified"] = max(v for v in chain["errors"].values() if v is not None)<5.e-5
    alignment = observe_alignment(a,r,cfg) if route=="axial" else None
    passed = bool(chain["verified"] and (alignment is None or alignment["verified"]))
    e = r["entry"]
    e2 = r["event_log"][1]["end_step"] if r["events"]>=2 else None
    early = bool(e and (e2 is None or e["tick"]*10 < e2))
    assert early==r["early"] and r["clean_full"]==bool(r["full"] and not early)
    return dict(label=label,wave=wave,root=m["root"],source=m["source"],task=m["task"],load=m["load"],
        trace=r["trace"],from_zero=r["from_zero"],clean_E12=r["clean_full"],raw_E12=r["full"],
        events=r["events"],early=early,entry_minus_E2_ms=2*(10*e["tick"]-e2) if e and e2 is not None else None,
        failure=r["failure"],violations=r["violations"],peak_N=r["peak"],max_TCP_mm=r["max_tcp_mm"],
        max_angle_deg=r["max_angle"],support_lost_loaded=r["loaded_unsupported"],verified=passed,
        alignment=alignment,observer=chain)


def effective(row):
    cfg = row["cfg"]
    if "routes" in cfg:
        routes=cfg["routes"]
        cfg=routes["push"] if row["task"].startswith("push") else routes[row["task"]]
        if cfg=="K":
            assert row["detail"]["route6"]=="K"
            return {}
    elif cfg.get("mode") in ("ref","route"):
        cfg = cfg["task"].get(row["task"],{})
    return cfg if isinstance(cfg,dict) else {}


def compared(left,right,x,y):
    detail = pair(left,right,x,y)
    ca,cb = effective(x[1]),effective(y[1])
    detail["changed_settings"] = sorted(k for k in set(ca)|set(cb) if ca.get(k)!=cb.get(k))
    detail["same_conditions"] = x[0]["source"] == y[0]["source"]
    detail["comparison"] = dict(peak_N=[v[1]["peak"] for v in (x,y)],
                                 tcp_mm=[v[1]["max_tcp_mm"] for v in (x,y)],
                                 permissions_early=[v[1]["early"] for v in (x,y)])
    # Measure physical displacement independently of the commanded pulse integral.
    n = min(len(x[2]["qpos"]),len(y[2]["qpos"]))
    q0,q1 = (v[2]["qpos"][:n] for v in (x,y))
    a,b = (Rotation.from_quat(q[:,[4,5,6,3]]).as_matrix() for q in (q0,q1))
    fore = np.sum((q1[:,:3]-q0[:,:3])*a[:,:,0],axis=1)*1000.
    height = (q1[:,2]-q0[:,2])*1000.
    pitch = (np.arcsin(-b[:,2,0])-np.arcsin(-a[:,2,0]))*1000.
    t = x[2]["aux"][:n-1,0]
    delta = {}
    for tick in (-100,-50,-25,-1,0,45,92):
        j = first(t==tick)
        if j is not None and y[2]["aux"][j,0]==tick:
            delta[str(tick)] = dict(tick=j,fore_mm=float(fore[j]),height_mm=float(height[j]),
                                    pitch_mrad=float(pitch[j]))
    detail["right_minus_left"] = delta
    return detail


def requests(arguments):
    all_jobs = {}
    waves = defaultdict(list)
    for file in sorted((G/"plans").glob("*.json")):
        wave = read(file)
        for job,spec in wave["tasks"].items():
            if "candidates" not in spec or spec.get("mode") not in ("full","fork"):
                continue
            assert job not in all_jobs
            all_jobs[job]=(file.stem,spec)
            waves[file.stem].append(job)
    chosen = set()
    for arg in arguments or ["18aligned"]:
        assert re.fullmatch(r"[A-Za-z0-9_-]+(:[A-Za-z0-9_-]+)?",arg)
        if ":" in arg:
            name,ident = arg.split(":")
            assert name in all_jobs and ident in {v["id"] for v in all_jobs[name][1]["candidates"]}
            chosen.add(arg)
            continue
        names = waves.get(arg) or ([arg] if arg in all_jobs else [n for n in all_jobs if n.startswith(arg)])
        if not names and arg=="phase":
            names = waves["20panel"]+waves["21ablate"]
        assert names, arg
        for name in names:
            chosen.update(name+":"+item["id"] for item in all_jobs[name][1]["candidates"])
    requested = chosen.copy()
    # Read the reference of each actual factorial comparison, even if it was sealed in a prior wave.
    for label in sorted(requested):
        name,ident = label.split(":")
        wave,spec = all_jobs[name]
        src = spec["source"]
        parents = []
        if isinstance(src,int) and 3<=src<=8:
            parents.append(f"gated{src:02d}")
            if name.startswith("cause"):
                parents.append(f"pitch{src:02d}")
            if name.startswith("remove"):
                parents.append(f"aligned{src:02d}")
        if name.startswith("cut"):
            parents.append("panel"+name[3:])
        for parent in parents:
            if parent in all_jobs:
                chosen.update(parent+":"+it["id"] for it in all_jobs[parent][1]["candidates"])
    ready = defaultdict(list)
    missing = []
    for label in sorted(chosen):
        name,ident = label.split(":")
        wave,spec = all_jobs[name]
        if not (G/"receipts"/(name+".json")).exists():
            missing.append(label)
            continue
        src = json.dumps(spec["source"],sort_keys=True)
        ready[src].append((label,wave))
    return ready,missing,requested


def should_compare(a,b):
    if a.startswith("gated"):
        return b.startswith(("aligned","pitch","trim"))
    if b.startswith("gated"):
        return a.startswith(("aligned","pitch","trim"))
    if a.startswith("panel") and b.startswith("panel"):
        return True
    if a.startswith("panel") or b.startswith("panel"):
        return (a if a.startswith("panel") else b).endswith(":policy")
    if a.startswith("cut") and b.startswith("cut"):
        return False
    if a.startswith("aligned") or b.startswith("aligned"):
        return not (a.startswith("cause") or b.startswith("cause"))
    if a.startswith("pitch") or b.startswith("pitch"):
        return not (a.startswith("remove") or b.startswith("remove"))
    return a.split(":")[0]==b.split(":")[0]


@torch.no_grad()
def main(args):
    assert __debug__ and not os.environ["CUDA_VISIBLE_DEVICES"] and torch.get_num_threads()==1
    by_source,missing,requested = requests(args)
    cases,pairs = {},[]
    for labels in by_source.values():
        rows={}
        for label,wave in labels:
            rows[label]=load(label)
            cases[label]=inspect(label,rows[label],wave)
            cases[label]["requested"]=label in requested
        for i,(a,_) in enumerate(labels):
            for b,_ in labels[i+1:]:
                if (a in requested and b in requested and len(requested)==2) or should_compare(a,b):
                    # Put the policy, trimmed case or preexisting control on the left.
                    left,right=a,b
                    if b.startswith(("gated","pitch","aligned","panel")) and not a.startswith(("gated","aligned","panel")):
                        left,right=b,a
                    pairs.append(compared(left,right,rows[left],rows[right]))
        del rows
    checked = [z for label,z in cases.items() if label in requested]
    errors = defaultdict(float)
    for entry in cases.values():
        for stage in ("observer","alignment"):
            for k,v in (entry[stage] or {}).get("errors",{}).items():
                if v is not None:
                    errors[k] = max(errors[k],v)
    return dict(physics_steps=0,training_updates=0,script=sha(Path(__file__)),
        requested=len(requested),checked=len(checked),verified=sum(v["verified"] for v in checked),
        references=len(cases)-len(checked),missing=missing,complete=not missing and all(v["verified"] for v in cases.values()),
        max_errors=dict(errors),cases=cases,pairs=pairs,
        note="Only sealed native records. No dispatch, physical integration or fitting. The pregrasp decision uses the previous station estimate and template clock. A nonzero gate may still send zero trim. Measured pose differences use common ticks, with signed forward in the left body frame. The main force drives startup and terminal release. Cumulative scheduling uses its previous completed value. A legacy pre-replacement peak is reported separately from the applied sequence.")
    

if __name__=="__main__":
    print(json.dumps(main(sys.argv[1:]),allow_nan=False,sort_keys=True))
