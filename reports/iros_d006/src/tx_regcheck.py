"""D006 read-only Regulator audit. Run after src/env.sh.

python -B "$G/src/tx_regcheck.py" end03 end06 old03_conv old03_hybrid
A wave name such as 12full selects sealed reg_run jobs in that wave.
Accepts job:id, job, and wave arguments. Default covers all completed reg_run jobs.
"""
from collections import defaultdict
import json
import os
from pathlib import Path
import re
import sys

import numpy as np
import torch

from n6_check import G, load, read, sha
from tx_proof import policy_observations, matched, previous, peak, fade, first, difference
from tx_model import Sense
from effort_proxy import tcp_jacobian

TOL = 5.e-5


def kernel(force):
    return .02*(.18781047*force+.07461221*abs(force)*force)


def estimate_axis(a,row,t,end,base,observer):
    s = a["sensor"]
    extra = observer!=row["detail"]["model6"]
    if not extra:
        return base, None
    idx = np.flatnonzero((t>=-23)&(t<end)&(np.arange(len(t))>=row["origin"]//10))
    f = np.zeros_like(base)
    error = 0.
    if len(idx):
        p,u = s[:,:52],s[:,52:75]
        interp = np.r_[False,np.maximum.accumulate(a["control"][:-1,3]>=4)]
        actor = Sense(observer,seed="mean")
        stop = idx[-1]+1
        f[idx] = actor.batch(p[:stop],u[:stop],interp[:stop])[idx]
        actor.prime(p[:idx[0]],u[:idx[0]])
        online = np.stack([actor.update(p[j],u[j],interp[j]) for j in idx])
        error = peak(online-a["aux"][idx,38:41])
        # This diagnostic holds the final estimate after the active interval.
        f[stop:] = f[idx[-1]]
    return f,error


def replay(a,row):
    data = row["detail"]
    cfg = row["cfg"]
    tech,route = data["model6"],data["route6"]
    if cfg.get("mode") in ("route","ref"):
        cfg = cfg["task"].get(row["task"],{})
    h = a["aux"]
    assert h.shape[1]>=42
    origin = row["origin"]//10
    t = a["control"][:,2]-data["begin4"]
    end = data["begin6"]-data["begin4"]
    if route=="K":
        assert not np.any(h[origin:,1:18])
        return dict(verified=True,route=route,primary=tech,updates=0,errors={})
    body,ft,smooth,errors,n = policy_observations(a,row,cfg,t,end,origin)
    out = dict(route=route,primary=tech,updates=n,errors=errors)
    if route!="axial":
        out["verified"] = max(v for v in errors.values() if v is not None)<TOL
        return out
    ticks = np.arange(len(t))
    observer = cfg.get("axial_observer",tech)
    assert observer==data["axial_observer"] and tech==cfg.get("sense",tech)
    f,stream = estimate_axis(a,row,t,end,body,observer)
    errors["aux_force"] = peak(f-h[:,38:41])
    errors["aux_stream"] = stream
    # Independent kinematics with the immediately preceding measured joint configuration.
    z = tcp_jacobian(a["sensor"][:-1,16:22].astype(float))[2][:,:,-1]
    active = (t>0)&(t<end)&(ticks>=origin)
    def project(values):
        return np.where(active,np.r_[0.,np.sum(z*values[1:],axis=1)],0.)
    axial = project(f)
    integral = np.cumsum(kernel(axial))
    held = axial.copy()
    if active.any():
        last = int(np.flatnonzero(active)[-1])
        held[last+1:] = axial[last]
    profile = cfg.get("drift","measured")
    budget = previous(integral) if profile=="measured" else (
        .054*np.maximum(0.,t-42) if profile=="time" else np.zeros(len(t)))
    factor = fade((budget-cfg.get("d0",1.45))/cfg.get("ds",3.4))*fade(
        (t-cfg.get("start",91))/cfg.get("window",36))
    factor[:origin] = 0.
    # The inherited running peak was sampled before the auxiliary model replaced
    # this interval. Keep that historical statistic distinct from the used integral.
    interim = previous(integral)+kernel(project(body))
    peak_used = max(0.,float(integral.max()))
    interim_peak = max(0.,float(interim.max()))
    errors.update(axis=peak(held-h[:,27]),integral=peak(integral-h[:,28]),
                  budget=peak(budget-h[:,29]),factor=peak(factor-h[:,30]),
                  report_interim=abs(data["peak_mm"]-interim_peak),
                  report_final=abs(data["dose_mm"]-float(integral[-1])))
    # Unload uses the previous retiming offset and previous filtered primary force.
    u = t+previous(h[:,7])
    clock = np.cumsum((t>=0)&(ticks>=origin))-1
    hit = first((t>=0)&(t<end)&(u>=cfg.get("onset",end-58))&(ticks>=origin))
    amplitude = None
    unload = np.zeros(len(t))
    if hit is not None:
        assert clock[hit]==data["unload_start"]
        amplitude = float(fade((smooth[hit-1]-1.2)/1.9))
        assert abs(amplitude-data["unload_fraction"])<TOL
        elapsed = clock-clock[hit]
        unload = cfg.get("relief",0.)*amplitude*fade((elapsed+1)/cfg.get("duration",16))*fade((end+57-t)/42)
        unload[:hit] = 0.
    else:
        assert data["unload_start"] is None
    errors.update(clock=peak(clock[origin:]-h[origin:,41]),unload=peak(unload-h[:,34]))
    # Signals recorded before the primary controller filters its original startup.
    prog = end-31
    q = factor*fade((prog+5-u)/cfg.get("returning",68))
    shift = q[:,None]*[cfg.get("tangent",0.),cfg.get("radial",0.),cfg.get("up",0.)]
    extra = factor if cfg.get("posture","active")=="active" else fade((t-76)/42)
    if cfg.get("posture")=="none":
        extra = extra*0.
    target = (extra*fade((u-92)/62)*fade((prog-u)/70))[:,None]*[
        cfg.get("new_z",0.),cfg.get("new_pitch",0.),cfg.get("new_roll",0.)]
    errors["direct_IK_shift"] = peak(shift-h[:,31:34])
    errors["extra_posture"] = peak(target-h[:,23:26])
    activation = first(factor>0)
    assert data["response_tick"]==(None if activation is None else int(t[activation]))
    out.update(verified=bool(max(v for v in errors.values() if v is not None)<TOL),
        axial_observer=observer,profile=profile,integral_terms=int(active.sum()),
        activation_tick=activation,activation_t=data["response_tick"],
        signed_end_mm=float(integral[-1]),used_peak_mm=peak_used,
        historical_peak_mm=data["peak_mm"],peak_reporting_delta_mm=data["peak_mm"]-peak_used,
        unload_trigger=hit,unload_template_t=int(t[hit]) if hit is not None else None,
        unload_actual_elapsed=data["unload_start"],unload_amplitude=amplitude,
        max_unload_mm=peak(unload),first_unload=first(unload>0),
        measured_vs_startup_max_N=peak((body-f)[active]),first_integral_use=first(budget!=0),
        max_schedule=float(factor.max()),peak_extra_posture=np.max(abs(target),axis=0).tolist())
    return out


def pair(left,right,x,y):
    ma,ra,a = x
    mb,rb,b = y
    result = matched(left,right,x,y)
    channels = result["channels"]
    for name,sl in (("unload_mm",slice(34,35)),("carry_m",slice(35,38)),
                    ("axial_vector",slice(38,41)),("axial_scalar",slice(27,28))):
        channels[name] = difference(a["aux"][:,sl],b["aux"][:,sl])
    k = result["actual"]["prefix_decisions"]
    common = min(k+1,len(a["sensor"]),len(b["sensor"]))
    result["same_input_until_inclusive"] = common-1
    result["same_input_force_delta_N"] = peak(a["aux"][:common,1:4]-b["aux"][:common,1:4])
    result["same_input_aux_delta_N"] = peak(a["aux"][:common,38:41]-b["aux"][:common,38:41])
    result["same_input_integral_delta_mm"] = peak(a["aux"][:common,28]-b["aux"][:common,28])
    result["same_input_budget_delta_mm"] = peak(a["aux"][:common,29]-b["aux"][:common,29])
    result["same_input_schedule_delta"] = peak(a["aux"][:common,30]-b["aux"][:common,30])
    result["events"] = [ra["events"],rb["events"]]
    result["angle_max"] = [ra["max_angle"],rb["max_angle"]]
    result["from_zero"] = [ra["from_zero"],rb["from_zero"]]
    return result


def enumerate_cases(args):
    selected, waves = set(),set()
    for arg in args:
        assert re.fullmatch(r"[a-zA-Z0-9_-]+(:[a-zA-Z0-9_-]+)?",arg)
        if (G/"plans"/(arg+".json")).exists():
            waves.add(arg+".json")
        else:
            selected.add(arg)
    groups = defaultdict(list)
    consumed = set()
    for p in sorted((G/"receipts").glob("*.json")):
        name = p.stem
        spec = read(G/"jobs"/name/"spec.json")
        if spec.get("worker")!="reg_run.py":
            continue
        wave = read(G/"jobs"/name/"issued.json")["wave"]
        for candidate in spec["candidates"]:
            label = name+":"+candidate["id"]
            consumed.update((name,label))
            if args and wave not in waves and name not in selected and label not in selected:
                continue
            source = json.dumps(spec["source"],sort_keys=True)
            groups[source].append((label,wave))
    assert not selected-consumed, sorted(selected-consumed)
    return groups


@torch.no_grad()
def main(args):
    assert __debug__ and torch.get_num_threads()==1 and not os.environ["CUDA_VISIBLE_DEVICES"]
    cases,pairs = {},[]
    for source,labels in enumerate_cases(args).items():
        rows = {}
        for label,wave in labels:
            m,r,a = rows[label] = load(label)
            evidence = replay(a,r)
            cases[label] = dict(wave=wave,root=r["root"],task=r["task"],load=r["load"],
                id=r["id"],source=m["source"],trace=r["trace"],from_zero=r["from_zero"],
                raw_E12=r["full"],clean_E12=r["clean_full"],early=r["early"],
                events=r["events"],failure=r["failure"],violations=r["violations"],
                truncated=r["truncated"],peak_angle_deg=r["max_angle"],peak_N=r["peak"],
                TCP_mm=r["max_tcp_mm"],support_loss_loaded=r["loaded_unsupported"],
                first_change_from_K=r.get("first_diff"),**evidence)
        for i,(left,wa) in enumerate(labels):
            for right,wb in labels[i+1:]:
                x,y=rows[left][1],rows[right][1]
                # Across large sweeps compare exact reruns or a single varied factor.
                # Within one named wave compare all assigned arms.
                names = set(x["cfg"])|set(y["cfg"])
                count = sum(x["cfg"].get(k)!=y["cfg"].get(k) for k in names)
                if wa!=wb and count>1 and len(labels)>2:
                    continue
                pairs.append(pair(left,right,rows[left],rows[right]))
    errors = defaultdict(float)
    for r in cases.values():
        for field,err in r["errors"].items():
            if err is not None:
                errors[field] = max(errors[field],err)
    return dict(physics_steps=0,training_updates=0,checked=len(cases),
        verified=sum(int(v["verified"]) for v in cases.values()),max_errors=dict(errors),
        cases=cases,pairs=pairs,script=sha(Path(__file__)),
        definition="Only sealed reg_run jobs. D is a signed axial proxy. The hybrid uses the main observer for startup, gates and terminal unload; the second observer replaces the integral increment. The time arm substitutes a ramp only in the scheduler. no_sum zeroes the scheduler input but still logs D. The clock arm replaces the primary measurement. The legacy peak is taken before this tick's hybrid replacement, with no decision authority. Equality of input histories is tested through the first changed applied command.")


if __name__=="__main__":
    print(json.dumps(main(sys.argv[1:]),allow_nan=False,sort_keys=True))
