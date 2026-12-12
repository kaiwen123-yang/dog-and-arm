"""Read-only D006 observer, signed TCP-axis integral and paired control verification.

After src/env.sh, call python -B "$G/src/tx_proof.py" axial03 axial06 stay03 stay06
or pass an explicit list of job:id labels. D005:job:id may be included as a comparator.
No labels selects sealed D006 drift_run and shape_run jobs.
"""
from collections import defaultdict
import json
import os
from pathlib import Path
import re
import sys

import numpy as np
import torch
from effort_proxy import tcp_jacobian
from n6_check import G, load, read, sha
from fresh2_precision import compare
from sense_proof import projection
from tx_model import Sense


def fade(v):
    a = np.clip(v,0.,1.)
    return a**3*(10.-15.*a+6.*a*a)


def peak(x):
    return float(np.max(np.abs(x))) if np.size(x) else 0.


def first(mask):
    ix = np.flatnonzero(mask)
    return int(ix[0]) if len(ix) else None


def previous(x):
    return np.concatenate((np.zeros_like(x[:1]),x[:-1]))


def policy_observations(a,r,z,t,finish,origin):
    aux = a["aux"]
    method = r["detail"]["model6"]
    s = a["sensor"]
    flags = np.r_[False,np.maximum.accumulate(a["control"][:-1,3]>=4)]
    assert np.array_equal(flags,np.arange(len(t))>(r["sw"] if r["sw"] is not None else len(t)))
    assert np.allclose(s[:,-2],.02*np.arange(len(t)),rtol=0,atol=1.e-5)
    assert np.array_equal(s[1:,52:75],a["low"][:-1,46:])
    assert np.array_equal(s[1:,68:75],a["applied"][:-1,2:])
    assert np.array_equal(aux[:,:1].ravel(),t)
    assert np.array_equal(a["roll"],aux[:,18])
    assert np.array_equal(a["low"][:,:2],aux[:,15:17])
    idx = np.arange(len(t))
    active = ((idx>=origin) & (t>=-104) & (t<finish+45) &
              ~previous(a["control"][:,6].astype(bool)))
    assert np.array_equal(active,aux[:,17])
    enabled = method in ("tx5","tx9","analytic","body5","body9")
    available = (idx>=origin) & (t>=-23) & (t<finish) & enabled
    assert np.array_equal(available,aux[:,26])
    sample = np.flatnonzero(active & available)
    vector = np.zeros((len(t),3))
    ft = np.zeros(len(t))
    stream_error = None
    if len(sample):
        model = Sense(method,z.get("seed","mean"))
        # No trajectory label, cursor, time or direct force enters the estimator.
        start,end = sample[0], sample[-1]+1
        p,u = s[:,:52],s[:,52:75]
        vector[sample] = model.batch(p[:end],u[:end],flags[:end])[sample]
        model.prime(p[:start],u[:start])
        # Check exactly the same state updates used in streaming inference.
        stream = np.stack([model.update(p[k],u[k],flags[k]) for k in sample])
        stream_error = peak(stream-aux[sample,1:4])
        ft[sample] = projection(a,sample,vector[sample],r["task"])
    elif method=="clock":
        ft[active] = z.get("clock_force",2.2)
    f = 0.
    smooth = np.zeros(len(t))
    for k in range(origin,len(t)):
        if active[k]:
            f += .33*(ft[k]-f)
        smooth[k] = f
    errors = dict(vector=peak(vector-aux[:,1:4]),stream=stream_error,
                  resistive=peak(ft-aux[:,4]),smoothed=peak(smooth-aux[:,5]))
    return vector,ft,smooth,errors,len(sample)


def sched(a, row):
    z = row["cfg"]
    aux = a["aux"]
    t = a["control"][:,2]-row["detail"]["begin4"]
    end = row["detail"]["begin6"]-row["detail"]["begin4"]
    origin = row["origin"]//10
    n = len(aux)
    shape = aux.shape[1]>=34
    vector,ft,smooth,errors,steps = policy_observations(a,row,z,t,end,origin)
    # Previous joint encoders determine the tool axis, never the current IK target.
    q = a["sensor"][:-1,16:22].astype(float)
    axis = tcp_jacobian(q)[2][:,:,-1]
    windows = (t>0)&(t<end)&(np.arange(n)>=origin)
    ax = np.r_[0.,np.sum(vector[1:]*axis,axis=1)]
    vals = ax[windows]
    ax[~windows] = 0.
    delta = .02*(.18781047*ax+.07461221*np.abs(ax)*ax)
    integral = np.cumsum(delta)
    held_axis = ax.copy()
    if windows.any():
        final = int(np.flatnonzero(windows)[-1])
        held_axis[final+1:] = ax[final]
    profile = z.get("drift","measured")
    d = previous(integral) if profile=="measured" else (
        np.maximum(t-42,0.)*.054 if profile=="time" else np.zeros(n))
    start,width = (z.get("start",91),z.get("window",36)) if shape else (61,30)
    k = fade((d-z.get("d0",1.45))/z.get("ds",3.4))*fade((t-start)/width)
    k[:origin] = 0.
    activation = first(k>0.)
    u = t+previous(aux[:,7])
    finish = end-31
    errors.update(axis=peak(held_axis-aux[:,27]),integral=peak(integral-aux[:,28]),
                  prior_budget=peak(d-aux[:,29]),envelope=peak(k-aux[:,30]))
    assert row["detail"]["response_tick"] == (int(t[activation]) if activation is not None else None)
    assert np.isclose(row["detail"]["dose_mm"],integral[-1],atol=5.e-5)
    scale = k if z.get("posture","active")=="active" else fade((t-76)/42)
    if z.get("posture")=="none":
        scale = scale*0.
    post = (scale*fade((u-92)/62)*fade((finish-u)/70))[:,None]*np.array(
        [z.get("new_z",0.),z.get("new_pitch",0.),z.get("new_roll",0.)])
    errors.update(extra_posture_target=peak(post-aux[:,23:26]))
    if shape:
        shift = (k*fade((finish+5-u)/z.get("returning",68)))[:,None]*np.array(
            [z.get("tangent",0.),z.get("radial",0.),z.get("up",0.)])
        errors["extra_shift_mm"] = peak(shift-aux[:,31:34])
        shift_report = dict(stage="shape",target_peak_mm=abs(shift).max(0).tolist(),
                            first_nonzero=first(np.any(shift!=0,axis=1)))
    else:
        shift_report = dict(stage="drift")
    # Medians use earlier estimates only, and influence the inherited startup before D activates.
    marks = []
    light,moderate = 0.,0.
    for when,h in ((12,5),(44,3)):
        at = first(t==when)
        if at is None:
            continue
        ids = np.flatnonzero((t>=-10)&(t<47)&(np.arange(n)<at))[-h:]
        assert len(ids)==h and ids[-1]<at
        m = float(np.median(ft[ids]))
        marks.append([when,m])
        if when==12:
            light = 1.-fade((m-.5)/.65)
        else:
            moderate = (1.-light)*(1.-fade((m-2.55)/.46))
    errors.update(medians=peak(np.asarray(marks)-np.asarray(row["detail"]["adjust"])),
                  light=float(abs(light-row["detail"]["light"])),
                  moderate=float(abs(moderate-row["detail"]["moderate"])))
    # Separate the radial contribution overwritten by the original Adaptive.act
    # from the new direct IK request in shape6. Both are retrospective checks.
    if not shape:
        response = np.zeros(n)
        demand = 0.
        for i in np.flatnonzero((t>=-23)&(t<end)):
            demand = max(demand,smooth[i-1] if t[i]>12 else 0.)
            response[i] = .82*response[i-1]+.18*float(fade((demand-.45)/1.1))
        pad=fade((t+102)/70)*fade((end+43-t)/41)
        center=(light*fade((t-12)/z.get("ramp_l",24))*z.get("lr",0.)+
                response*z.get("inward",-3.7)*fade((t-2)/34)*fade((z.get("fade_at",130)-t)/52))
        rad=moderate*fade((t-44)/z.get("ramp_m",9))*z.get("mr",0.)*fade((195-t)/75)
        predicted=pad*center+fade((t-20)/54)*fade((end+27-t)/40)*aux[:,6]*rad
        overwritten=pad*(z.get("bias",0.)+k*z.get("radial",0.)*fade((u-132)/65)*fade((finish+12-u)/48))
        errors["legacy_radial_mm"]=peak((predicted-aux[:,9])[windows])
        shift_report.update(overwritten_peak_mm=peak(overwritten[windows]),
                            hypothetical_retained_max_error_mm=peak((predicted+overwritten-aux[:,9])[windows]))
    max_error=max(v for v in errors.values() if v is not None)
    return dict(verified=bool(max_error<5.e-5),max_errors=errors,method=row["detail"]["model6"],
        seed=z.get("seed","mean"),profile=profile,force_updates=steps,activation_tick=activation,
        activation_template_t=row["detail"]["response_tick"],previous_interval_sum_mm=float(integral[-1]),
        peak_mm=float(integral.max()),integration_terms=len(vals),early_medians=marks,
        light=float(light),moderate=float(moderate),shift=shift_report,
        peak_posture_target=abs(post).max(0).tolist(),first_target_tick=first(np.any(post!=0.,axis=1)))


def difference(a,b):
    n = min(len(a),len(b))
    delta = abs(a[:n].astype(float)-b[:n].astype(float))
    if delta.ndim>1:
        delta = delta.max(1)
    k = first(delta>0)
    return dict(first=k, first_abs_delta=float(delta[k]) if k is not None else None,
                first_gt_1e_minus6=first(delta>1.e-6), max_delta=peak(delta))


def matched(lab1,lab2,A,B):
    ma,ra,a = A
    mb,rb,b = B
    for key in ("scene","root","task","arm","load","params","friction","damping","phase","scale"):
        assert ma[key]==mb[key], key
    z = compare(a,b)
    # compare() authenticates unrounded local body commands as well as high9,
    # physical states, camera history and all substeps preceding divergence.
    k = z["prefix_decisions"]
    n = min(len(a["applied"]),len(b["applied"]))
    assert np.array_equal(a["sensor"][:min(n,k+1)],b["sensor"][:min(n,k+1)])
    when = int(a["aux"][k,0]) if k<n else None
    changes = dict(high9=difference(a["applied"],b["applied"]),
                   leg12=difference(a["low"][:,30:42].clip(-1,1),b["low"][:,30:42].clip(-1,1)),
                   wheel4=difference(a["low"][:,42:46].clip(-1,1),b["low"][:,42:46].clip(-1,1)),
                   drive_2ms=difference(a["drive"],b["drive"]),
                   qpos=difference(a["qpos"],b["qpos"]),
                   qvel=difference(a["qvel"],b["qvel"]),
                   roll=difference(a["roll"],b["roll"]),
                   base_height_m=difference(a["qpos"][:,2],b["qpos"][:,2]))
    for field,sl in (("force",slice(1,4)),("resistance",slice(4,5)),
                     ("arm_request",slice(7,13)),("posture_command",slice(15,17)),
                     ("extra_posture",slice(23,26)),("integral",slice(28,29)),
                     ("schedule",slice(29,30)),("envelope",slice(30,31)),("shift",slice(31,34))):
        if min(a["aux"].shape[1],b["aux"].shape[1])>=sl.stop:
            changes[field] = difference(a["aux"][:,sl],b["aux"][:,sl])
    inputs = {}
    if k<n:
        for lab,array in ((lab1,a),(lab2,b)):
            aux = array["aux"][k]
            inputs[lab] = dict(tick=k,template_t=int(aux[0]),f=aux[1:4].tolist(),
                               Ft=float(aux[4]),body=array["low"][k,:2].tolist(),
                               high9=array["applied"][k].tolist(),axial_detail=aux[27:31].tolist())
    l,r = ra["cfg"],rb["cfg"]
    diff = sorted(a for a in set(l)|set(r) if l.get(a)!=r.get(a))
    return dict(left=lab1,right=lab2,source=ma["source"],changes=diff,
                matched_sensor_history=True,first_command_template_t=when,
                actual=z,channels=changes,first_command=inputs,raw_E12=[ra["full"],rb["full"]],
                clean_E12=[bool(w["full"] and not w["early"]) for w in (ra,rb)],
                first_failure=[ra["failure"],rb["failure"]])


def groups(names):
    chosen = [name for name in names if ":" in name]
    if chosen:
        yield chosen
    plain = [name for name in names if ":" not in name]
    if not names:
        plain = sorted(path.stem for path in (G/"receipts").glob("*.json")
                       if read(G/"jobs"/path.stem/"spec.json").get("worker") in
                       ("drift_run.py","shape_run.py"))
    for name in plain:
        assert re.fullmatch(r"[A-Za-z0-9_-]+",name)
        spec = read(G/"jobs"/name/"spec.json")
        yield [name+":"+x["id"] for x in spec["candidates"]]


@torch.no_grad()
def main(names):
    assert __debug__ and not os.environ["CUDA_VISIBLE_DEVICES"] and torch.get_num_threads()==1
    proofs = {}
    pairs = []
    for labels in groups(names):
        rows = {}
        for label in labels:
            m,r,a = rows[label] = load(label)
            assert label not in proofs
            check = sched(a,r) if not label.startswith("D005:") and r["detail"].get("route6")=="axial" else None
            proofs[label] = dict(root=r["root"],task=r["task"],load=r["load"],trace=r["trace"],
                                 mode=r["mode"],early=r["early"],events=r["events"],E12=r["full"],
                                 clean_E12=bool(r["full"] and not r["early"]),diagnostic=check)
        for i,left in enumerate(labels):
            for right in labels[i+1:]:
                if rows[left][0]["source"]!=rows[right][0]["source"]:
                    continue
                pairs.append(matched(left,right,rows[left],rows[right]))
    valid = [v["diagnostic"] for v in proofs.values() if v["diagnostic"]]
    return dict(physics_steps=0,training_updates=0,checked=len(valid),
                verified=sum(int(v["verified"]) for v in valid),rows=proofs,pairs=pairs,
                script=sha(Path(__file__)),note="Read-only inference and signed axial accumulation. D is a calibrated scheduling feature, not measured slip. Pairs share sensors through the first command difference. Nonidentical configurations can change several factors. A disable-D run retains the original observer. Channel thresholds use absolute native units and 1e-6. D005 labels are comparators only.")


if __name__=="__main__":
    print(json.dumps(main(sys.argv[1:]),allow_nan=False,sort_keys=True))
