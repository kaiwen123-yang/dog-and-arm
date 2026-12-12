"""D005 read-only feedback verification. No arguments selects archived-source jobs.

Pass explicit completed job names to include new roots. Their reference must be a
frame-zero K within the same job, or an authenticated matching K prerequisite.
An unavailable K is reported, never treated as a matched success.
"""
from collections import Counter
from pathlib import Path
import json
import os
import re
import sys
import numpy as np
from scipy.spatial.transform import Rotation
from sense import Sense
from force_data import JOBS as PREVIOUS, SRC as D004, sha, read, score_only
from force_eval import metrics
from effort_proxy import tcp_jacobian, SCALE
import torch

F = Path(os.environ["F"])
J = F/"jobs"
V = Path(os.environ["V"])


def first(mask):
    hits = np.flatnonzero(mask)
    return int(hits[0]) if len(hits) else None


def load(d, expected):
    assert sha(d/"trace.npz") == expected
    with np.load(d/"trace.npz", allow_pickle=False) as data:
        return {k:data[k] for k in data.files}


def previous(meta):
    key = meta["source"]
    if isinstance(key,int):
        item = read(D004/"panel.json")["K"][key]
        assert meta["K_trace"] == item["trace"]
        d = V/item["origin"]/item["key"]
    elif isinstance(key,str):
        d = PREVIOUS/key
        assert sha(d/"result.json") == read(PREVIOUS.parent/"receipts"/(key+".json"))["result_sha"]
    else:
        return None
    r = read(d/"result.json")
    assert r["root"] == meta["root"] and r["trace"] == meta["K_trace"]
    assert r["job"]["load"] == meta["load"] and r["task"] == meta["task"]
    return load(d,r["trace"])


def join(d, row, prefix):
    out = load(d/row["id"], row["trace"])
    if prefix is not None:
        assert row["origin"] == 10*len(prefix["applied"]) == len(prefix["signals"])
        for k in out:
            a = prefix[k]
            if k in ("qpos","qvel"):
                assert np.array_equal(a[-1],out[k][0])
                a = a[:-1]
            out[k] = np.concatenate((a,out[k]),axis=0)
    else:
        assert row["origin"] == 0
    return out


def check_order(a, row):
    s,c,low,u = (a[k] for k in ("sensor","control","low","applied"))
    n = len(u)
    assert n == row["decisions"] == len(s) == len(c) == len(low) == row["hidden_invariance"]
    assert len(a["qpos"]) == len(a["qvel"]) == n+1
    assert (n-1)*10 < len(a["signals"]) == len(a["wheel"]) == len(a["drive"]) == row["steps"] <= n*10
    assert np.array_equal(c[:,0],np.arange(n)) and np.allclose(s[:,-2],np.arange(n)*.02,atol=1e-5,rtol=0)
    assert np.array_equal(c[:,-9:].astype("f"),u)
    assert np.array_equal(low[:,30:46].clip(-1,1).astype("f"),low[:,46:62])
    assert np.array_equal(low[:,62:69],u[:,2:9])
    assert np.array_equal(s[1:,52:75],low[:-1,46:69])
    assert np.array_equal(s[1:,68:75],u[:-1,2:9])
    assert np.array_equal(low[:,26:30], low[:,42:46])
    assert np.isfinite(a["drive"]).all()
    flags = np.r_[False,np.maximum.accumulate(c[:-1,3]>=4)]
    sw = n if row["sw"] is None else row["sw"]
    assert np.array_equal(flags,np.arange(n)>sw)
    return flags,sw


def projection(a, idx, force, task):
    # Use the station estimate held on entry to act(), before updating with this observation.
    assert idx.min()>0
    estimate = a["control"][idx-1,8:15]
    p = a["sensor"][idx,:52]
    station, heading = ((.60,.30),45.) if task.startswith("pull") else ((1.935,0.),95.)
    up = -p[:,46:49].astype(float)
    up /= np.linalg.norm(up,axis=1)[:,None]
    x = np.array([1.,0.,0.])-up[:,0:1]*up
    x /= np.linalg.norm(x,axis=1)[:,None]
    level = np.stack((x,np.cross(up,x),up),axis=1)
    psi = np.deg2rad(heading) - np.arctan2(estimate[:,2],estimate[:,3])
    R = Rotation.from_euler("z",psi[:,None]).as_matrix() @ level
    delta = np.linalg.solve(R[:,:2,:2].transpose(0,2,1),estimate[:,:2,None])[:,:,0]
    tcp = tcp_jacobian(p[:,16:22])[0]
    radius = station-delta+(R@tcp[...,None])[:,:2,0]-np.array([1.5,-.425])
    world = (R@force[...,None])[:,:2,0]
    return (world[:,0]*radius[:,1] - world[:,1]*radius[:,0])/np.linalg.norm(radius,axis=1)


def fade(x):
    x = np.clip(x,0.,1.)
    return x**3*(10.-15.*x+6.*x*x)


def request(t, end, cfg, g, active):
    # Independent vectorized reconstruction of the v1 envelope and timing map.
    at = np.where(t>=0,fade((t-cfg.get("accelerate",46))/cfg.get("rise",48))*
                  (cfg.get("pace",0.)*g+cfg.get("fixed_rate",0.)),0.)
    ret = np.where(t<end-31,np.minimum(end-31,t+np.cumsum(at*active))-t,0.)
    ret -= np.where((t>10)&(t<105),cfg.get("soft",0.)*np.sin(np.pi*(t-10)/95.)**2,0.)
    pad = fade((t+102)/70)*fade((end+43-t)/41)
    response = fade((t-20)/54)*fade((end+27-t)/40)*(2*g-1 if cfg.get("bidir") else g)
    jaw = fade((t+9)/23)*fade((end-t)/22)*(cfg.get("pinch",0.)+g*cfg.get("jaw",0.))
    pulse = g*fade((t-31)/40)*fade((165-t)/44)
    shape = g*fade((t-31)/55)*fade((min(end-55,235)-t)/55)
    motion = [pad*cfg.get(k,0.)+response*cfg.get(v,0.) for k,v in
              (("pre","tang"),("center","rad"),("dz","lift"),("yaw","turn"))]
    return np.column_stack((ret,*motion,jaw,pulse*cfg.get("vx",0.),pulse*cfg.get("wz",0.),
                            shape*cfg.get("height",0.),shape*cfg.get("pitch",0.)))*active[:,None]


def replay(a,row):
    flags,sw = check_order(a,row)
    s, aux, c = a["sensor"],a["aux"],a["control"]
    cfg = row["cfg"] if row["task"].startswith("pull") or row["cfg"].get("both_sides") else {}
    method = cfg.get("sense","none")
    direct = method in ("analytic","body5","body9")
    assert method == row["detail"]["sense"]
    t = c[:,2]-row["detail"]["begin4"]
    end = row["detail"]["begin6"]-row["detail"]["begin4"]
    active = (t>=-104)&(t<end+45)&np.r_[True,c[:-1,6]==0]&bool(cfg)
    active[:row["origin"]//10] = False
    assert np.array_equal(active,aux[:,17]) and np.array_equal(t,aux[:,0])
    predicted = np.zeros((len(t),3))
    ft = np.zeros(len(t))
    idx = np.flatnonzero(active & (t>=-23) & (t<end))
    if direct and len(idx):
        # The only channels passed to the force estimator are current p, prior u and prior interpolation.
        observer = Sense(method,cfg.get("seed","mean"))
        predicted[idx] = observer.batch(s[:,:52],s[:,52:75],flags)[idx]
        ft[idx] = projection(a,idx,predicted[idx],row["task"])
    elif method=="clock":
        ft[active] = cfg.get("clock_force",2.2)
    band = None
    switch = 0
    if "band" in cfg:
        when = cfg.get("when",55)
        hit = first((t==when)&(np.arange(len(t))>=row["origin"]//10))
        lo,hi = cfg["band"]
        prior = np.flatnonzero((t>=-20)&(t<90)&(np.arange(len(t))<hit))[-6:] if hit is not None else []
        selected = False
        median = measured = margin = None
        if hit is not None:
            assert len(prior)==6 and max(prior)<hit
            median = float(np.median(ft[prior]))
            measured = float(np.median(aux[prior,4]))
            margin = min(abs(measured-lo),abs(measured-hi))
            assert measured == row["detail"]["band_measurement"] and abs(median-measured)<5.e-5
            selected = bool(lo<=measured<=hi)
            assert selected == (row["detail"]["band_trigger"]==when)
            if (lo<=median<=hi) != selected:
                raise AssertionError("force replay straddles a band boundary")
        switch = hit if selected else len(t)
        cfg = dict(cfg,detect=when,lower=-1.,span=.5,accelerate=when+1) if selected else dict(detect=9999)
        band = dict(when=when,tick=hit,bounds_N=[lo,hi],prior_ticks=[int(k) for k in prior],
                    prior_template_t=[int(t[k]) for k in prior],
                    previous_six_N=[float(aux[k,4]) for k in prior],
                    median_N=measured, replay_median_N=median, nearest_boundary_N=margin,
                    decision=("not_reached" if hit is None else ("selected" if selected else
                        ("below" if measured<lo else "above"))),selected=selected,
                    latest_interval_end_tick=(int(prior[-1]) if len(prior) else None),
                    preselection_zero=bool(not np.any(aux[:switch,6:17])))
        assert band["preselection_zero"]
    f, peak, value = 0.,0.,0.
    smooth = np.zeros(len(t))
    gate = np.zeros(len(t))
    for i in range(len(t)):
        if active[i]:
            f = .67*f+.33*ft[i]
            if t[i]>=cfg.get("detect",18):
                peak = max(peak,f)
                amount = peak if cfg.get("latch",True) else f
                target = fade((amount-cfg.get("lower",.65))/cfg.get("span",1.20))
                value += float(np.clip(target-value,-.06,.06))
        smooth[i],gate[i] = f,value
    req = request(t,end,cfg,gate,active)
    off = request(t,end,cfg,gate*0.,active)
    req[:switch] = 0.
    off[:switch] = 0.
    err = dict(force_N=float(np.max(abs(predicted-aux[:,1:4]))),
               tangent_N=float(np.max(abs(ft-aux[:,4]))),
               filtered_N=float(np.max(abs(smooth-aux[:,5]))),
               gate=float(np.max(abs(gate-aux[:,6]))),
               request=float(np.max(abs(req-aux[:,7:17]))))
    force_ok = max(err[k] for k in ("force_N","tangent_N","filtered_N")) < 5.e-5
    first_obs = int(idx[0]) if len(idx) and direct else None
    first_request = first((abs(aux[:,7:17])>0).any(1))
    first_gate_request = first((abs(req-off)>1.e-12).any(1))
    first_trigger = first(active & (t>=cfg.get("detect",18)) & (smooth>cfg.get("threshold",1.15)))
    first_arm = first((abs(aux[:,7:13])>0).any(1))
    first_body = first((abs(aux[:,13:17])>0).any(1))
    allowed = active & (c[:,6]==0)
    pulse = (abs(aux[:,13:15])>0).any(1) & allowed
    assert np.array_equal(a["applied"][pulse,:2],aux[pulse,13:15].astype("f"))
    assert np.array_equal(a["low"][:,:2],aux[:,15:17]*allowed[:,None])
    loaded = {}
    if first_obs is not None:
        truth,masks = score_only(a["qpos"],a["qvel"],a["signals"],idx,sw)
        for key in ("loaded","both","net_gt_05"):
            selected = masks[key]
            loaded[key] = metrics(aux[idx[selected],1:4],truth[selected])
    return dict(method=method,band=band,seed=cfg.get("seed","mean") if direct else None,
                force_samples=len(idx) if direct else 0, first_estimate=first_obs,
                first_trigger=first_trigger,first_gate=first(aux[:,6]>0),
                first_request=first_request, first_request_template_t=int(t[first_request]) if first_request is not None else None,
                first_arm_request=first_arm,first_body_request=first_body,
                first_gate_dependent_request=first_gate_request,
                first_gate_request_template_t=int(t[first_gate_request]) if first_gate_request is not None else None,
                gate_peak=float(aux[:,6].max()), loaded_force_score=loaded, residuals=err,
                feedback_reproduced=bool(force_ok and err["gate"]<2.e-5 and err["request"]<2.e-4),
                verified_order=True)


def change(a, b=None, limit=1.e-6):
    if b is None:
        delta = np.abs(a)
    else:
        n = min(len(a),len(b))
        delta = np.abs(a[:n].astype(float)-b[:n].astype(float))
    if delta.ndim==2:
        delta = delta.max(1)
    k = first(delta>0)
    return dict(first=k, at_first=float(delta[k]) if k is not None else None,
                first_above_limit=first(delta>limit), limit=limit,
                maximum=float(delta.max()) if len(delta) else None)


def state(a):
    q,v = a["qpos"],a["qvel"]
    R = Rotation.from_quat(q[:,[4,5,6,3]]).as_matrix()
    return np.column_stack(((v[:,:3]*R[:,:,0]).sum(1),(v[:,3:6]*R[:,2,:]).sum(1),
                            q[:,2], np.arcsin(-R[:,2,0])))


def responses(a,b,row):
    low,cmd = a["low"],a["applied"]
    report = dict(first_direct_leg_edit=change(low[:,30:42],low[:,14:26],1.e-8),
                  max_direct_leg_rad=float(abs(low[:,2:14]).max()),
                  low_clip_ticks=int((abs(low[:,30:46])>1).any(1).sum()),
                  actual_drive_substeps=len(a["drive"]))
    if b is None:
        report["baseline"]="no_matching_K"
        return report
    report["baseline"]="native" if "low" in b else "historical"
    cmd0 = b["applied"]
    high = change(cmd,cmd0)
    report["high9"] = high
    # Use old sensor k+1 as the archived receipt for the 23 targets at k.
    low0 = b["low"][:,46:] if "low" in b else b["sensor"][1:,52:75]
    report["low23"] = change(low[:,46:], low0)
    report["high_request"] = change(a["control"][:,-9:],b["control"][:,-9:])
    report["leg_target"] = change(low[:,46:58],low0[:,:12])
    report["wheel_target"] = change(low[:,58:62],low0[:,12:16])
    report["arm_rad"] = change(cmd[:,2:8]*SCALE,cmd0[:,2:8]*SCALE)
    report["jaw_mm"] = change(cmd[:,8]*50.,cmd0[:,8]*50.,1.e-4)
    report["base"] = change(cmd[:,:2],cmd0[:,:2])
    report["joint_rad"] = change(a["sensor"][:,16:22],b["sensor"][:,16:22])
    report["leg_rad"] = change(a["sensor"][:,:12],b["sensor"][:,:12])
    report["wheel_rad_s"] = change(a["sensor"][:,35:39],b["sensor"][:,35:39],1.e-4)
    report["arm_substep_torque"] = change(a["signals"][:,19:25],b["signals"][:,19:25])
    report["door_substep_force_N"] = change(a["signals"][:,14:17],b["signals"][:,14:17])
    if "drive" in b:
        report["drive_substep"] = change(a["drive"],b["drive"])
    body,body0 = state(a),state(b)
    for i, key in enumerate(("vx_m_s","wz_rad_s","height_m","pitch_rad")):
        report[key] = change(body[:,i],body0[:,i])
    n = min(len(cmd),len(cmd0))
    k = min([q for q in (high["first"],report["low23"]["first"],n) if q is not None])
    report["independent_prefix"] = all(np.array_equal(a[f][:end],b[f][:end]) for f,end in
        (("qpos",k+1),("qvel",k+1),("sensor",min(n,k+1)),("applied",k),("signals",10*k)))
    report["first_applied"] = k if k<n else None
    report["qpos"] = change(a["qpos"],b["qpos"])
    return report


def inspect(name):
    assert re.fullmatch(r"[A-Za-z0-9_-]+",name)
    d = J/name
    receipt = read(F/"receipts"/(name+".json"))
    assert receipt["result_sha"] == sha(d/"result.json") and receipt["issued_sha"] == sha(d/"issued.json")
    r, spec, issued = (read(d/k) for k in ("result.json","spec.json","issued.json"))
    assert r["key"] == name and spec["worker"] in ("native5_run.py","native5_resume.py","flex_run.py")
    assert r["spec_sha"] == issued["spec_sha"] == sha(d/"spec.json")
    assert r["meta"] == read(d/"native_plan.json")
    assert r["meta"]["decision"] == issued["decision_sha"] == sha(F/"src"/"decision.json")
    assert r["source"] == r["meta"]["source"] == spec["source"]
    assert len(r["rows"]) == len(spec["candidates"])
    assert r["physics_steps"] == r["shared_steps"] + sum(v["physics_steps"] for v in r["rows"])
    prefix = None
    if r["mode"] == "fork":
        if spec.get("prefix_from"):
            parent = J/spec["prefix_from"]
            assert (d/"prefix").resolve() == (parent/"prefix").resolve()
            assert read(F/"receipts"/(parent.name+".json"))["result_sha"] == sha(parent/"result.json")
            assert r["shared"] == read(parent/"result.json")["shared"]
        assert read(d/"prefix"/"result.json") == r["shared"]
        prefix = load(d/"prefix",r["shared"]["trace"])
    baseline = previous(r["meta"])
    if baseline is None:
        for parent in spec.get("needs", []):
            if not re.fullmatch(r"new[0-9]+_(lo|mid|hi)",parent):
                continue
            old = J/parent
            ref = read(F/"receipts"/(parent+".json"))
            assert sha(old/"result.json")==ref["result_sha"] and sha(old/"issued.json")==ref["issued_sha"]
            prior = read(old/"result.json")
            assert prior["meta"]==r["meta"] and prior["mode"]=="full"
            k = next(q for q in prior["rows"] if q["id"]=="K" and not q["cfg"])
            assert k["from_zero"] and k["origin"]==0 and k["root"]==r["meta"]["root"]
            baseline = join(old,k,None)
            check_order(baseline,k)
            break
    out = []
    for row, item in zip(r["rows"],spec["candidates"]):
        assert row["id"] == item["id"] and row["cfg"] == {k:v for k,v in item.items() if k!="id"}
        assert row == read(d/row["id"]/"result.json") and row["root"] == r["meta"]["root"]
        a = join(d,row,prefix)
        check = replay(a,row)
        actual = responses(a,baseline,row)
        obs = check["first_gate_dependent_request"]
        app = actual.get("first_applied")
        if check["method"] not in ("analytic","body5","body9") or obs is None:
            relation = "no_feedback_request"
        elif app is None:
            relation = "no_paired_command_difference"
        elif app<obs:
            relation = "fixed_change_precedes_feedback_request"
        else:
            relation = "paired_command_difference_at_or_after_feedback_request"
        if check["band"] is not None:
            band = check["band"]
            band["first_actual_vs_K"] = app
            band["first_actual_t"] = int(a["aux"][app,0]) if app is not None else None
            if actual.get("baseline")!="no_matching_K":
                assert app is None or (band["selected"] and app>=band["tick"])
        out.append(dict(job=name, candidate=row["id"],cfg=row["cfg"],task=row["task"],load=row["load"],root=row["root"],
                        trace=row["trace"],source=r["source"],mode=r["mode"],E12=row["full"],
                        failure=row["failure"], events=row["events"], early=row["early"],
                        observed=check, actual=actual, relation=relation))
        if baseline is None and not row["cfg"]:
            baseline = a
    return out


def reference_bands():
    """Frozen w07 counterfactual gate on the old K logs. No new commands, no rescue claims."""
    rows = []
    for i,it in enumerate(read(D004/"panel.json")["K"]):
        d = V/it["origin"]/it["key"]
        old = read(d/"result.json")
        a = load(d,it["trace"])
        s,c = a["sensor"],a["control"]
        sw = old["sw"]
        assert np.array_equal(s[1:,68:75],a["applied"][:-1,2:])
        start = int(c[sw,2])
        t = c[:,2]-start
        hit = first(t==55)
        row = dict(index=i,task=it["task"],load=it["load"],root=it["root"],trace=it["trace"],
                   decision="not_reached",tick=hit,E12=old["full"],last_t=int(t[-1]))
        if hit is not None:
            idx = np.arange(hit-6,hit)
            assert np.array_equal(t[idx],np.arange(49,55))
            # Only the suffix ending at t=54 is needed (include four warmup states).
            cut = hit-10
            f = Sense("body5","mean").batch(s[cut:hit,:52],s[cut:hit,52:75],np.arange(cut,hit)>sw)[-6:]
            ft = projection(a,idx,f,it["task"])
            med = float(np.median(ft))
            row.update(median_N=med,previous_six_N=ft.tolist(),
                       decision="below" if med<1.1 else "above" if med>3.35 else "selected")
        rows.append(row)
    return rows


def retrieve(info):
    d = J/info["job"]
    r = read(d/"result.json")
    data = next(v for v in r["rows"] if v["id"]==info["candidate"])
    prefix = None if not r["shared"] else load(d/"prefix",r["shared"]["trace"])
    return join(d,data,prefix)


def matched(rows):
    """Pair only same-source controls differing in one specified factor."""
    results = []
    for i,left in enumerate(rows):
        x = left["cfg"]
        if x.get("sense") not in ("body5","body9"):
            continue
        for j,right in enumerate(rows):
            if i==j or right["source"] != left["source"] or right["root"] != left["root"]:
                continue
            y = right["cfg"]
            changed = {k for k in set(x)|set(y) if x.get(k)!=y.get(k)}
            if not changed:
                if j<=i or left["mode"]==right["mode"]:
                    continue
                tag = "fork_vs_full"
            elif changed <= {"sense","seed","clock_force"}:
                if y.get("sense") in ("body5","body9") and j<=i:
                    continue
                tag = "estimator"
            elif changed <= {"height","pitch"} and not any(y.get(k,0.) for k in ("height","pitch")):
                tag = "remove_posture"
            elif changed <= {"vx","wz"} and not any(y.get(k,0.) for k in ("vx","wz")):
                tag = "remove_wheel"
            elif changed <= {"vx","wz","height","pitch"} and not any(y.get(k,0.) for k in ("vx","wz","height","pitch")):
                tag = "remove_body"
            else:
                continue
            a,b = retrieve(left),retrieve(right)
            trace = responses(a,b,None)
            details = {k:trace[k] for k in ("independent_prefix","first_applied","high9","low23",
                       "wheel_target","leg_target","vx_m_s","wz_rad_s","height_m","pitch_rad",
                       "drive_substep","qpos")}
            details["equal_duration"] = len(a["drive"]) == len(b["drive"])
            details["identical_dynamics"] = all(np.array_equal(a[f],b[f]) for f in
                ("applied","drive","qpos","qvel","signals"))
            for field,indices in (("tangent",4),("gate",6),("request",slice(7,17,1))):
                details[field] = change(a["aux"][:,indices],b["aux"][:,indices])
            for kind, sl in (("leg",slice(0,12)),("wheel",slice(12,16)),("arm",slice(16,23))):
                details[kind+"_drive_substep"] = change(a["drive"][:,sl],b["drive"][:,sl])
            results.append(dict(source=left["source"],kind=tag,
                                left=left["job"]+"/"+left["candidate"],
                                right=right["job"]+"/"+right["candidate"],
                                E12=[left["E12"],right["E12"]],delta=details))
    return results


def main(names):
    assert __debug__ and not os.environ["CUDA_VISIBLE_DEVICES"] and torch.get_num_threads()==1
    if not names:
        names = sorted(p.stem for p in (F/"receipts").glob("*.json")
                       if (J/p.stem/"spec.json").exists()
                       and (spec:=read(J/p.stem/"spec.json")).get("worker") in ("native5_run.py","native5_resume.py","flex_run.py")
                       and isinstance(spec.get("source"),(int,str)))
    rows = [row for key in names for row in inspect(key)]
    return dict(physics_steps=0,training_updates=0,n=len(rows),jobs=names,
                roots=len({row["root"] for row in rows}),rows=rows,paired=matched(rows),
                w07_old_K_offline_no_dispatch=reference_bands(),
                reproduced=sum(row["observed"]["feedback_reproduced"] for row in rows),
                prefix_checked=sum(row["actual"].get("independent_prefix") is True for row in rows),
                counts=dict(Counter(row["relation"] for row in rows)),
                note="Retrospective replay. Tick 0 is the first pre-command observation. Indices containing substep refer to 2 ms, other absolute indices to 20 ms. Clock/gate sensitivity is evaluated at the same observed cursor. A timing association alone does not show incremental benefit. Old K low commands are recovered from the next observation except for the final unavailable interval.")


if __name__ == "__main__":
    print(json.dumps(main(sys.argv[1:]),allow_nan=False,sort_keys=True))
