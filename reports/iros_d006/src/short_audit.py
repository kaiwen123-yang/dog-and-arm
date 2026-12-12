"""D006 pull15 appendix. Sealed development trajectories only; no integration or dispatch.

After sourcing the D006 env.sh:
    python -B "$G/src/short_audit.py" [--complete]
A partial audit retains the registered denominator and lists missing or invalid receipts.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import traceback
import numpy as np

from n6_check import G, F, read, sha, load
from fresh2_precision import compare
from effort_proxy import SCALE
from sense import Sense
from sense_proof import projection

STAGES = ("approach_base","settle","reach_handle","grasp","open","hold","release",
          "retreat_arm","post_release_hold","stow","retreat_base","final")
WAVES = ("25short","26shortold","27shortnew")
OLD = {i:f"D005:team{i:02d}:team" for i in (0,1,2,9,10,11)}
OLD.update({8:"D005:stage08_hi:team",12:"D005:catch_hi_0:s15",
            16:"D005:phase16_hi:refined",20:"D005:phase20_hi:refined"})
SETTINGS = dict(pull8=(8.,57,16),pull6=(6.,57,12),later=(9.,47,14),earlier=(6.,72,20))
GROUPS = ("all","open_hold",*STAGES)


def register(name):
    file = G/"plans"/(name+".json")
    plan = read(file)
    assert plan["name"]==name and plan["decision"]==sha(G/"src"/"decision.json")
    assert all(sha(G/"src"/k)==v for k,v in plan["sources"].items())
    primary = read(G/"plans"/"20panel.json")["tasks"]["panel40_hi"]["candidates"]
    inherited = next(c for c in primary if c["id"]=="refined")["task"]["pull15"]
    if name=="25short":
        jobs = {f"short{i}":i for i in (0,9,8,12,16,20)}
        tags = list(SETTINGS)
    elif name=="26shortold":
        jobs = {f"oldshort{i}":i for i in OLD}
        tags = ["pull8","earlier"]
    else:
        jobs = {f"newshort{i}_{level}":i for i in (56,60) for level in ("hi","mid","lo")}
        tags = ["refined","pull8","earlier"]
    assert set(jobs)==set(plan["tasks"])
    for job,i in jobs.items():
        s = plan["tasks"][job]
        assert s["worker"]=="short_run.py" and s["mode"]==("fork" if name=="25short" else "full")
        assert not any(s.get(k) for k in ("cutoff","stop_tick"))
        if i in (0,1,2,9,10,11):
            assert s["source"]==i
        else:
            assert s["source"]==dict(index=i,load=job.split("_")[-1] if name=="27shortnew" else "hi")
        assert [z["id"] for z in s["candidates"]]==tags
        for item in s["candidates"]:
            cfg = item.copy()
            tag = cfg.pop("id")
            if tag!="refined":
                assert tuple(cfg.pop(k) for k in ("mm","remaining","length"))==SETTINGS[tag]
            assert cfg==inherited
    return jobs,tags,sha(file)


def sections(g):
    phase = g[:,0].astype(int)
    assert np.array_equal(g[:,0],phase) and phase.min()==0 and phase.max()<12
    masks = {tag:phase==i for i,tag in enumerate(STAGES)}
    return dict(all=np.ones(len(g),bool),open_hold=masks["open"]|masks["hold"],**masks)


def risk(v,mask):
    # Strictly greater than 6 N. Measure all runs at native 2 ms, including a short last period.
    idx = np.flatnonzero(mask)
    if not len(idx):
        return dict(n=0,exposure_ms=0,peak_N=None,peak_step=None,above6_steps=0,above6_ms=0,
                    longest_above6_ms=0,intervals=0,first_above6_step=None)
    p = int(idx[np.argmax(v[idx])])
    over = mask & (v>6.)
    edges = np.diff(np.r_[0,over,0].astype(int))
    begins = np.flatnonzero(edges==1)
    ends = np.flatnonzero(edges==-1)
    lengths = ends-begins
    assert lengths.sum()==over.sum()
    return dict(n=len(idx),exposure_ms=2*len(idx),peak_N=float(v[p]),peak_step=p,
                above6_steps=int(over.sum()),above6_ms=2*int(over.sum()),
                longest_above6_ms=2*int(lengths.max(initial=0)),intervals=len(begins),
                first_above6_step=int(begins[0]) if len(begins) else None)


def fade(v):
    x = np.clip(v,0.,1.)
    return x**3*(10.-15.*x+6.*x*x)


def unload(r,a):
    cfg,h = r["cfg"],a["aux"]
    assert h.shape[1]==21 and cfg.get("sense")=="body5"
    info = r["detail"]
    end = info["begin6"]-info["begin4"]
    n = len(h)
    t = a["control"][:,2]-info["begin4"]
    assert np.array_equal(t,h[:,0])
    origin = r["origin"]//10
    clock = np.cumsum(t>=0)-1
    assert np.array_equal(clock[origin:],h[origin:,18])
    s = a["sensor"]
    flags = np.r_[False,np.maximum.accumulate(a["control"][:-1,3]>=4)]
    assert np.array_equal(flags,np.arange(n)>(r["sw"] if r["sw"] is not None else n))
    ix = np.flatnonzero((h[:,17]>0)&(t>=-23)&(t<end))
    force = np.zeros((n,3))
    ft = np.zeros(n)
    if len(ix):
        # Only the 52 public measurements, previous applied 23-vector and past interpolation flag.
        stop = ix[-1]+1
        force[ix] = Sense("body5",seed="mean").batch(s[:stop,:52],s[:stop,52:75],flags[:stop])[ix]
        ft[ix] = projection(a,ix,force[ix],"pull15")
    smooth = np.zeros(n)
    for j in range(1,n):
        smooth[j] = smooth[j-1]+.33*(ft[j]-smooth[j-1]) if h[j,17] else smooth[j-1]
    error = max(float(np.max(abs(force-h[:,1:4]))),float(np.max(abs(ft-h[:,4]))),
                float(np.max(abs(smooth-h[:,5]))))
    assert error<5.e-5
    at = t+np.r_[0.,h[:-1,7]]
    candidates = np.flatnonzero((t>=0)&(t<end)&(at>=end-cfg.get("remaining",0)))
    tick = int(candidates[0]) if len(candidates) and cfg.get("mm") else None
    weight,gap = np.zeros(n),np.zeros(n)
    if tick is not None:
        assert clock[tick]==info["onset"]
        weight[tick:] = fade((smooth[tick-1]-1.2)/1.9)
        gap = cfg["mm"]*weight*fade((clock-clock[tick]+1)/cfg["length"])*fade((end+57-t)/42)
    else:
        assert info["onset"] is None
    residual = float(np.max(abs(gap-h[:,19])))
    assert residual<5.e-5 and np.max(abs(weight-h[:,20]))<5.e-5
    return dict(onset_tick=tick,onset_elapsed=info["onset"],weight=info["weight"],
                prior_filtered_N=float(h[tick-1,5]) if tick is not None else None,
                peak_request_mm=float(h[:,19].max()),max_replay_error_mm=residual,estimator_error_N=error)


def inspect(label,tag,m,r,a):
    g=a["signals"]
    assert r["task"]==m["task"]=="pull15" and not r["truncated"]
    assert np.allclose(np.linalg.norm(g[:,14:17],axis=1),g[:,1],atol=1.e-9,rtol=1.e-9)
    stats = {k:risk(g[:,1],sel) for k,sel in sections(g).items()}
    assert abs(stats["all"]["peak_N"]-r["peak"])<1.e-9
    assert stats["open_hold"]["peak_N"]==r["loaded_peak"]
    assert sum(stats[k]["above6_ms"] for k in STAGES)==stats["all"]["above6_ms"]
    assert all(event["phase"]==STAGES[j] for j,event in enumerate(r["event_log"]))
    e = r["entry"]
    e2 = r["event_log"][1]["end_step"] if r["events"]>=2 else None
    early = bool(e and (e2 is None or 10*e["tick"]<e2))
    assert early==r["early"]
    clean = r["full"] and not early
    assert r.get("clean_full",clean)==clean
    if r["full"]:
        assert stats["open_hold"]["above6_ms"]==0 and r["max_tcp_mm"]<=5.
    current = not label.startswith("D005:")
    return dict(label=label,method=tag,root=m["root"],source=m["source"],load=m["load"],
                trace=r["trace"],events=r["events"],mode=r["mode"],from_zero=r["from_zero"],
                raw_E12=r["full"],clean_E12=clean,early=early,violations=r["violations"],failure=r["failure"],
                permit_minus_E2_ms=2*(10*e["tick"]-e2) if e and e2 is not None else None,
                max_angle_deg=r["max_angle"],tcp_mm=r["max_tcp_mm"],force=stats,
                all_stage_cap_and_E12=bool(r["full"] and not stats["all"]["above6_steps"]),
                unload=unload(r,a) if current else None)


def magnitude(x):
    return float(np.max(np.abs(x))) if len(x) else None


def compare_rows(before,after,summary,check_request=True):
    ma,ra,a = before
    mb,rb,b = after
    for key in ("root","task","load","phase","params","arm","scale","friction","damping","scene"):
        assert ma[key]==mb[key],key
    delta = compare(a,b)
    n = min(ra["decisions"],rb["decisions"])
    k = delta["prefix_decisions"]
    assert k<=n
    request = summary["unload"]["onset_tick"]
    first = k if k<n else None
    # Some historical team comparisons predate Catch. Report pre-intervention
    # differences instead of attributing such changes to terminal unloading.
    timing = "unchanged"
    if first is not None:
        timing = ("before_or_without_request" if request is None or first<request else
                  "at_request" if first==request else "after_request")
    u0,u1 = a["applied"][:n],b["applied"][:n]
    angular = (u1[:,2:8].astype(float)-u0[:,2:8])*SCALE
    start = request if request is not None else n
    stop = min(n,start+10)
    # Values after either parent terminates have no matched counterfactual.
    matched = slice(start,stop)
    common_steps = min(len(a["signals"]),len(b["signals"]))
    s0,s1 = a["signals"][:common_steps],b["signals"][:common_steps]
    terminal = {}
    for part,mask in sections(s1).items():
        if part not in ("open_hold","release"):
            continue
        same_stage = mask & sections(s0)[part]
        same_stage[:10*start] = False
        terminal[part] = dict(common_substeps=int(same_stage.sum()),
            max_force_delta_N=magnitude(s1[same_stage,1]-s0[same_stage,1]),
            max_tcp_delta_mm=magnitude((s1[same_stage,2]-s0[same_stage,2])*1000))
    return dict(before_trace=ra["trace"],after_trace=rb["trace"],comparison=delta,first_command=first,
        onset=request,first_command_relative_to_request=timing if check_request else "between_candidates",
        first_command_abs_delta_rad=magnitude(angular[k]) if first is not None else None,
        first_10_command_ticks_max_arm_delta_rad=magnitude(angular[matched]),
        first_10_ticks_measured_arm_delta_rad=magnitude(
            b["sensor"][matched,16:22].astype(float)-a["sensor"][matched,16:22]),
        common_after_request=terminal,paired_steps=common_steps,
        E12=[ra["full"],rb["full"]],clean_E12=[r["full"] and not r["early"] for r in (ra,rb)],
        early=[ra["early"],rb["early"]],new_adverse=sorted(set(rb["violations"])-set(ra["violations"])),
        new_early=bool(rb["early"] and not ra["early"]))


def totals(rows):
    force = {}
    for phase in GROUPS:
        valid = [r["force"][phase] for r in rows if r["force"][phase]["n"]]
        force[phase] = dict(reached=len(valid),peak_N=max((v["peak_N"] for v in valid),default=None),
            exposure_ms=sum(v["exposure_ms"] for v in valid),above6_ms=sum(v["above6_ms"] for v in valid),
            above6_cases=sum(v["above6_ms"]>0 for v in valid),intervals=sum(v["intervals"] for v in valid),
            longest_above6_ms=max((v["longest_above6_ms"] for v in valid),default=0))
    return dict(cases=len(rows),roots=len(set(r["root"] for r in rows)),from_zero=sum(r["from_zero"] for r in rows),
                raw_E12=sum(r["raw_E12"] for r in rows),clean_E12=sum(r["clean_E12"] for r in rows),
                early=sum(r["early"] for r in rows),
                all_stage_cap_and_E12=sum(r["all_stage_cap_and_E12"] for r in rows),force=force)


def paired_total(rows):
    return dict(n=len(rows),gains=sum((not r["E12"][0]) and r["E12"][1] for r in rows),
        losses=sum(r["E12"][0] and not r["E12"][1] for r in rows),
        clean_gains=sum((not r["clean_E12"][0]) and r["clean_E12"][1] for r in rows),
        clean_losses=sum(r["clean_E12"][0] and not r["clean_E12"][1] for r in rows),
        new_adverse=sum(bool(r["new_adverse"] or r["new_early"]) for r in rows),
        changed=sum(r["comparison"]["changed"] for r in rows),
        same_history_until_terminal_request=sum(
            r["first_command_relative_to_request"]!="before_or_without_request" for r in rows))


def audit_wave(name):
    jobs,tags,h = register(name)
    new = name=="27shortnew"
    cases,missing,bad = {},[],[]
    for job,i in jobs.items():
        if not (G/"receipts"/(job+".json")).is_file():
            missing.append(job)
            continue
        try:
            ref = job+":refined" if new else OLD[i]
            origin = load(ref)
            assert origin[1]["from_zero"] and origin[1]["task"]=="pull15"
            source = read(G/"jobs"/job/"spec.json")["source"]
            assert origin[0]["source"]==source
            baseline = inspect(ref,"refined",*origin)
            rows,comparisons = {"refined":baseline},{}
            traces = {}
            for tag in tags:
                if tag=="refined":
                    continue
                label = job+":"+tag
                pack = load(label)
                assert pack[0]["source"]==source
                rows[tag] = inspect(label,tag,*pack)
                comparisons[tag] = compare_rows(origin,pack,rows[tag])
                if tag in ("pull8","earlier"):
                    traces[tag] = pack
            direct = compare_rows(traces["pull8"],traces["earlier"],rows["earlier"],False)
            cases[job] = dict(index=i,load=baseline["load"],root=baseline["root"],
                              rows=rows,against_baseline=comparisons,pull8_vs_earlier=direct)
        except Exception as e:
            bad.append(dict(job=job,reason=repr(e),line=traceback.format_exc().splitlines()[-2]))
    methods = list(dict.fromkeys(["refined",*tags]))
    summary = {tag:totals([v["rows"][tag] for v in cases.values()]) for tag in methods}
    paired = {tag:paired_total([v["against_baseline"][tag] for v in cases.values()]) for tag in methods[1:]}
    def groupby(key):
        return {group:{tag:totals([v["rows"][tag] for v in cases.values() if v[key]==group])
                       for tag in methods} for group in sorted({v[key] for v in cases.values()})}
    complete = not missing and not bad
    if complete:
        assert len(cases)==len(jobs) and summary["refined"]["roots"]==(2 if new else 6)
    return dict(plan=h,expected_jobs=len(jobs),expected_current_arms=len(jobs)*len(tags),
                sealed_current_arms=len(cases)*len(tags),complete=complete,missing=missing,invalid=bad,
                cases=cases,methods=summary,paired=paired,by_load=groupby("load"),
                by_index=groupby("index") if new else {})


def disjoint_development():
    # Compare the two immutable source identities against earlier project-native rows.
    from scripts.mm09.common import scene
    import hashlib
    r=Path(os.environ["R"])
    registry=read(r/"jobs/domain-train-pull15-00-nominal/domain_plan.json")["partitions"]
    assert len(registry)==len(set(registry.values()))==80
    def fp(s):
        raw=json.dumps([s["side"],s["goal"],s["perturbation"]],sort_keys=True,separators=(",",":"))
        return hashlib.sha256(raw.encode()).hexdigest()
    novel={str(i):scene("iros-01a26974-d006-native-dev",i) for i in (56,60)}
    hashes={i:fp(z) for i,z in novel.items()}
    assert len(set(hashes.values()))==2 and set(hashes.values()).isdisjoint(registry.values())
    old=set(registry.values())
    old.update(row["root"] for row in read(r/"src/panel.json")["K"])
    signatures=set()
    for home in (F,G):
        for file in (home/"jobs").glob("*/native_plan.json"):
            if file.parent.name.startswith("newshort"):
                continue
            issued=read(file.parent/"issued.json")
            wave=issued.get("wave","")
            if home==G and wave[:2].isdigit() and int(wave[:2])>=27:
                continue
            rec=read(file)
            assert fp(rec["scene"])==rec["root"]
            old.add(rec["root"])
            signatures.add(json.dumps(rec["scene"]["perturbation"],sort_keys=True))
    assert set(hashes.values()).isdisjoint(old)
    assert all(json.dumps(s["perturbation"],sort_keys=True) not in signatures for s in novel.values())
    return dict(historical_distinct_keys=len(old),new_roots=hashes,prior_intersection=[])


def audit():
    assert __debug__ and not os.environ["CUDA_VISIBLE_DEVICES"]
    data={name:audit_wave(name) for name in WAVES}
    complete=all(v["complete"] for v in data.values())
    search,old,new=[data[k] for k in WAVES]
    overlap = {}
    for sample,u in search["cases"].items():
        target = "oldshort"+str(u["index"])
        if target not in old["cases"]:
            continue
        v=old["cases"][target]
        assert u["root"]==v["root"] and u["load"]==v["load"]
        overlap[sample]={}
        for arm in ("pull8","earlier"):
            a,b=[load(r["rows"][arm]["label"])[2] for r in (u,v)]
            match=compare(a,b)
            overlap[sample][arm]=dict(identical_physics=match["identical_physical_trace"],
                equal_E12=u["rows"][arm]["raw_E12"]==v["rows"][arm]["raw_E12"],
                equal_force=u["rows"][arm]["force"]==v["rows"][arm]["force"])
    prior = {v["root"] for panel in (search,old) for v in panel["cases"].values()}
    fresh = {v["root"] for v in new["cases"].values()}
    assert not prior.intersection(fresh)
    origins=disjoint_development()
    for r in new["cases"].values():
        assert origins["new_roots"][str(r["index"])]==r["root"]
    # No selection from full-start or independent development outcomes.
    ranking = sorted(SETTINGS,key=lambda k:(-search["paired"][k]["gains"],
        search["paired"][k]["losses"],search["paired"][k]["new_adverse"],list(SETTINGS).index(k)))
    return dict(physics_steps=0,training_updates=0,complete=complete,waves=data,
        search_order=ranking if search["complete"] else None,
        old_repeat_check=overlap,independence=origins,old_fresh_root_collision=0,source_sha=sha(Path(__file__)),
        note="25short shared-prefix development, 26shortold historical full starts and 27shortnew independent 56/60 full starts are never pooled. Baselines are source matched. E12 uses native grading. Clean E12 excludes early entry. Net force norm is measured at 2 ms including the terminal partial period. Strictly above 6 N is reported in every phase separately, not retroactively added to the native release criterion. All-stage cap plus E12 is an additional descriptive count. A missing phase is unreached; no force exposure is imputed. First command comparisons use binary64 clipped legs and wheels and high-level applied commands. Steps and ticks are zero based.")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--complete",action="store_true")
    args=parser.parse_args()
    out=audit()
    print(json.dumps(out,sort_keys=True,allow_nan=False))
    if any(w["invalid"] for w in out["waves"].values()) or (args.complete and not out["complete"]):
        sys.exit(1)
