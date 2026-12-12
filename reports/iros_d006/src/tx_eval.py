"""Read-only matched D006 evaluation, including shift-development trajectories."""
from collections import defaultdict
import hashlib
import os
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from scipy.spatial.transform import Rotation
import torch

from force_data import JOBS, dataset, manifest, read, sha
from force_eval import delay, metrics
from force_run import SEEDS, parents, predict as conv_predict, put, reload_model, status
from force_sensitivity import check_split, checked
from tx_model import HOME, HISTORY, Sense, predict, restore

MODELS = ("tx9","tx5","body9","body5","clock")
TOL = 5.e-5


def panel(key):
    if key=="tx-eval":
        return manifest(parents("mixed","dev"),"dev")
    assert key=="tx-shift"
    receipt = checked("shifteval-summary")
    d = JOBS/"shifteval-summary"
    assert receipt["evidence"]["shift_plan.json"]==sha(d/"shift_plan.json")
    frozen = read(d/"shift_plan.json")["rows"]
    rows = manifest([r["key"] for r in frozen],"shift_dev")
    assert rows==frozen and len(rows)==16
    return rows


def fingerprints(rows):
    # Rounded public 5-state keys. Any identical 9-state history also shares its last five.
    # The check is conservative: it ignores wheel angle, labels and interpolation flags.
    for r in rows:
        with np.load(JOBS/r["key"]/"trace.npz",allow_pickle=False) as a:
            s = a["sensor"].astype(float)
            z = np.ascontiguousarray(np.rint(np.c_[s[:,:12],s[:,16:75]]*1.e5).astype("<i8"))
        for k in range(16,len(z)):
            yield hashlib.sha256(z[k-4:k+1].tobytes()).digest()


def source_distance(train,rows):
    def pose(r):
        p = read(JOBS/r["key"]/"domain_plan.json")["scenes"][r["design_root"]]
        v = p["perturbation"]
        return p["side"], np.asarray([v[k] for k in ("dx","dy","yaw")])
    t = {r["root"]:pose(r) for r in train}
    v = {r["root"]:pose(r) for r in rows}
    distances = []
    for rt,(side,a) in t.items():
        for rv,(other,b) in v.items():
            if side!=other:
                continue
            xy = float(np.linalg.norm(a[:2]-b[:2])*1000)
            yaw = float(abs(a[-1]-b[-1]))
            distances.append(dict(train=rt,valid=rv,xy_mm=xy,yaw_deg=yaw))
            assert xy>1. or yaw>.1, "near-identical physical origin"
    return distances


def masks_and_axes(rows,meta,clean):
    masks = defaultdict(list)
    axes,segments = [],[]
    pos = 0
    for r,(info,parts) in zip(rows,meta):
        assert info["key"]==r["key"]
        with np.load(JOBS/r["key"]/"trace.npz",allow_pickle=False) as a:
            q,g = a["qpos"],a["signals"]
        ticks = np.arange(16,r["decisions"])
        end = pos+len(ticks)
        assert len(ticks)==info["windows"] and len(ticks)>0
        # Scoring only: positive resistance opposes increasing hinge angle.
        xy = -.095 if r["task"].startswith("pull") else .095
        theta = np.arctan2(.724,xy)+np.deg2rad(g[(ticks-1)*10,3])
        tang = np.column_stack((np.sin(theta),-np.cos(theta),np.zeros(len(theta))))
        R = Rotation.from_quat(q[ticks-1][:,[4,5,6,3]]).as_matrix()
        axes.append((R.transpose(0,2,1)@tang[...,None])[...,0])
        loaded = parts["loaded"]
        active = loaded & parts["both"] & parts["net_gt_05"]
        late = np.zeros(len(ticks),bool)
        late[np.flatnonzero(loaded)[-25:]] = True
        novel = r["variant"].endswith(("low_outboard_brake","high_inboard_ramp"))
        groups = dict(**parts, active=active, tail=late,
                      high_pull=loaded & r["task"].startswith("pull") & (r["load"]=="hi"),
                      high_pull25=loaded & (r["task"]=="pull25") & (r["load"]=="hi"),
                      novel_motion=loaded & novel)
        for k,m in groups.items():
            masks[k].append(m)
            if k in ("all","loaded","moving","stopped","tail","active","high_pull25","novel_motion"):
                masks["distinct_"+k].append(m & clean[pos:end])
        segments.append((pos,end,info))
        pos=end
    assert pos==len(clean)
    return {k:np.concatenate(v) for k,v in masks.items()}, np.vstack(axes), segments


def stats(p,y,tangent,idx):
    a,b = p[idx],y[idx]
    out = metrics(a,b)
    if len(a):
        yr = np.sum(b*tangent[idx],axis=1)
        pr = np.sum(a*tangent[idx],axis=1)
        strong = abs(yr)>.5
        out.update(tangent_MAE_N=float(abs(pr-yr).mean()),tangent_bias_N=float((pr-yr).mean()),
                   tangent_p95_N=float(np.quantile(abs(pr-yr),.95)),
                   sign_n=int(strong.sum()), wrong_sign=int(np.sum(strong & (pr*yr<=0))))
    return out


def score(predictions,y,tangent,masks,segments):
    by_window = {}
    by_root = {}
    by_trace = {}
    roots = defaultdict(list)
    for start,end,info in segments:
        idx = np.arange(start,end)
        roots[info["root"]].append(idx)
        by_trace[info["key"]] = dict(root=info["root"],task=info["task"],load=info["load"],
            variant=info["variant"],peak_2ms_N=info["peak_2ms_N"],full=info["full"],windows=len(idx),
            onset={name:delay(p[idx],y[idx]) for name,p in predictions.items()},
            loaded={name:stats(p,y,tangent,idx[masks["loaded"][idx]]) for name,p in predictions.items()})
    for part,m in masks.items():
        idx = np.flatnonzero(m)
        by_window[part] = {name:stats(p,y,tangent,idx) for name,p in predictions.items()}
        by_root[part] = {}
        for root,slices in roots.items():
            ids = np.concatenate(slices)
            sel = ids[m[ids]]
            if len(sel):
                by_root[part][root] = {name:stats(p,y,tangent,sel) for name,p in predictions.items()}
    paired = {}
    for tag,group in by_root.items():
        if not group:
            continue
        pairs = {}
        for h in (9,5):
            for base in ("analytic",f"body{h}","clock"):
                name = f"tx{h}_vs_{base}"
                pairs[name] = {}
                for seed in (*SEEDS,"mean"):
                    ref = base if base=="analytic" else f"{base}_{seed}"
                    method = f"tx{h}_{seed}"
                    gain = {root:v[ref]["vector_mean_N"]-v[method]["vector_mean_N"] for root,v in group.items()}
                    pairs[name][str(seed)] = dict(gains_N=gain,root_mean_gain_N=float(np.mean(list(gain.values()))),
                                                  better=sum(z>0 for z in gain.values()),
                                                  worse=sum(z<0 for z in gain.values()))
        paired[tag] = pairs
    return by_window,paired,by_root,by_trace


def inference(x,idx,train):
    predictions = dict(zero=np.zeros((len(idx),3)),analytic=x["f"][idx].numpy().astype(float))
    weights = {}
    for seed in SEEDS:
        t = HOME/"jobs"/f"tx-train-{seed}"
        q = JOBS/f"force-mixed-train-{seed}"
        record = read(t/"result.json")
        assert sha(t/"result.json")==read(HOME/"receipts"/(t.name+".json"))["result_sha"]
        assert sha(t/"tx_plan.json")==record["plan"] and read(t/"tx_plan.json")["parents"]==train
        prev = checked(q.name)
        assert read(q/"force_plan.json")["parents"]==train
        for name in MODELS:
            tx = name in HISTORY
            plan = record if tx else prev
            checksum = plan["models"][name]["sha"]
            fn = restore if tx else reload_model
            net,z = fn((t if tx else q)/(name+".pt"),name,checksum,plan["plan"])
            assert z["seed"]==seed and z["final"]==plan["models"][name]["final"]
            assert plan["reload"]["verified"][name]["exact"]
            fun = predict if tx else conv_predict
            p = torch.cat([fun(net,x,batch,z) for batch in idx.split(512)])
            assert torch.isfinite(p).all()
            tag = f"{name}_{seed}"
            predictions[tag] = p.numpy().astype(float)
            weights[tag] = dict(sha=checksum,parameters=sum(a.numel() for a in net.parameters()))
    for name in MODELS:
        predictions[name+"_mean"] = np.mean([predictions[f"{name}_{s}"] for s in SEEDS],axis=0)
    return predictions, weights


def online(predictions,segments):
    chosen = {}
    for start,end,info in segments:
        if info["root"] not in chosen or info["variant"].endswith("high_reference"):
            chosen[info["root"]] = (start,end,info)
    results = {}
    methods = ["analytic","body5","body9","tx5","tx9"]
    for method in methods:
        for seed in ((*SEEDS,"mean") if method in HISTORY else ("mean",)):
            actor = Sense(method,seed)
            name = method if method=="analytic" else f"{method}_{seed}"
            timings,stream_errors,cut_errors = [],[],[]
            for start,end,info in chosen.values():
                with np.load(JOBS/info["key"]/"trace.npz",allow_pickle=False) as a:
                    s,c,u = a["sensor"],a["control"],a["applied"]
                assert np.array_equal(s[1:,68:75],u[:-1,2:])
                p,prev = s[:,:52],s[:,52:75]
                flags = np.r_[False,np.maximum.accumulate(c[:-1,3]>=4)]
                switch = info["sw"] or len(s)//2
                begin = max(16,min(switch-4,len(s)-20))
                stop = min(begin+20,len(s))
                actor.prime(p[:begin],prev[:begin])
                expected = predictions[name][start:end]
                for k in range(begin,stop):
                    t = perf_counter_ns()
                    value = actor.update(p[k],prev[k],flags[k])
                    timings.append((perf_counter_ns()-t)*1.e-6)
                    stream_errors.append(float(np.max(abs(value-expected[k-16]))))
                first = begin-actor.h+1
                series = actor.batch(p[first:stop],prev[first:stop],flags[first:stop])
                cut_errors.append(float(np.max(abs(series[actor.h-1:]-expected[begin-16:stop-16]))))
            results[name] = dict(calls=len(timings),max_stream_error_N=max(stream_errors),
                                 truncated_error_N=max(cut_errors),p50_ms=float(np.median(timings)),
                                 p95_ms=float(np.quantile(timings,.95)),p99_ms=float(np.quantile(timings,.99)),
                                 max_ms=max(timings),over_20ms=sum(v>20 for v in timings),
                                 sources=[v[2]["key"] for v in chosen.values()])
    return results


@torch.no_grad()
def evaluate(key,d):
    assert __debug__ and os.environ["CUDA_VISIBLE_DEVICES"]=="" and torch.get_num_threads()==1
    train = manifest(parents("mixed","train"),"train")
    rows = panel(key)
    split = check_split(train,rows)
    split["physical_distances"] = source_distance(train,rows)
    if key=="tx-shift":
        split["ordinary_dev"] = check_split(panel("tx-eval"),rows)["stats"]
    put(d/"progress.json",status(key,0,stage="validated physical source keys",trajectories=len(rows)))
    prior = set(fingerprints(train))
    clean = np.array([v not in prior for v in fingerprints(rows)],dtype=bool)
    put(d/"validation_plan.json",dict(train=train,valid=rows,split=split,seed_order=list(SEEDS),
        parameters="fixed last checkpoints, no calibration or tuning",
        source=sha(Path(__file__)),online_tolerance_N=TOL,matched_physical_origin_rejected="same side, <=1 mm XY and <=0.1 deg yaw",
        distinct="excludes windows whose last five public states and previous targets match any train window after rounding to 1e-5. This stricter subset complements the D004 common panel.",
        overlapping_windows=int((~clean).sum()),distinct_mask_sha=hashlib.sha256(clean.tobytes()).hexdigest()))
    x,y,idx,meta = dataset(rows)
    masks,axes,segments = masks_and_axes(rows,meta,clean)
    put(d/"progress.json",status(key,0,stage="predicting",windows=len(idx)))
    predictions, weights = inference(x,idx,train)
    latencies = online(predictions,segments)
    qualified = all(max(z["max_stream_error_N"],z["truncated_error_N"])<TOL and z["p95_ms"]<20
                    for z in latencies.values())
    put(d/"progress.json",status(key,0,stage="paired scoring",windows=len(idx)))
    by,paired,roots,cases = score(predictions,y.numpy().astype(float),axes,masks,segments)
    files = {}
    for name,z in (("by_window",by),("paired",paired),("by_root",roots),("cases",cases)):
        dest = d/(name+".json")
        put(dest,z)
        files[name]=sha(dest)
    focus = {tag:{name:r for name,r in methods.items() if name.endswith("_mean") or name=="analytic"}
             for tag,methods in by.items() if methods["analytic"]["n"]}
    put(d/"result.json",status(key,0,qualified=qualified,plan=sha(d/"validation_plan.json"),files=files,
        trajectories=len(rows),roots=len({r["root"] for r in rows}),windows=len(idx),distinct_windows=int(clean.sum()),
        seeds=list(SEEDS),weights=weights,latency=latencies,groups=focus,
        definition="Loaded requires eight complete open/hold intervals. Active additionally requires both fingers and >0.5 N net force. Tail is up to the final 25 loaded windows per trace. Positive resistance opposes increasing hinge angle. Signs scored for absolute true tangential force >0.5 N. Clock uses only commanded task, time and reference progress. _mean denotes the vector ensemble, not the mean of seed errors. Positive paired gain means smaller vector error.",
        note="Read-only simulation observer evaluation. CPU hot call timings exclude observation and controller. Qualification checks numerical parity and sampled p95 below 20 ms, not scientific superiority. No E12 gains inferred."))
