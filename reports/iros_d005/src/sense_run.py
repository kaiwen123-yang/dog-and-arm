"""D005 observational deployment check on D002 K and independent D004 development roots."""
import os
from pathlib import Path
import sys
from time import perf_counter_ns

import numpy as np
import torch

from sense import HISTORY, Sense, WEIGHTS
from force_data import JOBS, SRC, TASKS, manifest, onboard, read, score_only, sha
from force_eval import delay, metrics
from force_run import SEEDS, parents, predict, put, reload_model, status

TOL_N = 5.e-5
S = Path(__file__).resolve().parent
METHODS = {"analytic": ("analytic", 4101)}
METHODS.update({f"{name}_{seed}": (name, seed) for name in WEIGHTS for seed in (*SEEDS, "mean")})


def inventory():
    v = Path(os.environ["V"])
    assert sha(SRC/"panel.json") == read(SRC/"decision.json")["abc"]["k_table_sha256"]
    cases = []
    for row in read(SRC/"panel.json")["K"]:
        d = v/row["origin"]/row["key"]
        r = read(d/"result.json")
        assert r["job"]["controller"] == "K" and r["trace"] == row["trace"] == sha(d/"trace.npz")
        assert r["plan"] == sha(d.parent/"plan.json") and r["root"] == row["root"]
        cases.append(("D002", d, r))
    keys = [f"domain-dev-{task}-00-mix_{band}_reference"
            for task in TASKS for band in ("low","mid","high")]
    for row in manifest(keys, "dev"):
        d = JOBS/row["key"]
        assert read(JOBS.parent/"receipts"/(d.name+".json"))["result_sha"] == sha(d/"result.json")
        cases.append(("D004", d, read(d/"result.json")))
    train = manifest(parents("mixed","train"),"train")
    assert {r["root"] for r in train}.isdisjoint(r["root"] for _,_,r in cases)
    assert len({r["trace"] for _,_,r in cases}) == len(cases) == 24
    return cases


def separate_reload():
    nets = {}
    for seed in SEEDS:
        d = JOBS/f"force-mixed-train-{seed}"
        for name, mapping in WEIGHTS.items():
            net, z = reload_model(d/(name+".pt"),name,mapping[seed],sha(d/"force_plan.json"))
            assert z["seed"] == seed and z["writer_pid"] != os.getpid()
            nets[f"{name}_{seed}"] = net,z
    return nets


def offline(nets, p, u, control, task, ticks):
    # Frozen D004 projection and prediction. No live actor is given this array.
    v = onboard(p,u,control[:,2],control[:,3],task)
    data = {k:torch.from_numpy(v[k].astype("f")) for k in ("x","f")}
    idx = torch.from_numpy(ticks.astype("int64"))
    pred = {"analytic":v["f"][ticks]}
    for name, (net,z) in nets.items():
        pred[name] = torch.cat([predict(net,data,b,z) for b in idx.split(512)]).numpy().astype(float)
    for name in WEIGHTS:
        pred[name+"_mean"] = np.mean([pred[f"{name}_{s}"] for s in SEEDS],axis=0)
    return pred


def stats(values):
    a = np.asarray(values)/1e6
    return dict(n=len(a), mean_ms=float(a.mean()), p50_ms=float(np.median(a)),
                p95_ms=float(np.quantile(a,.95)), p99_ms=float(np.quantile(a,.99)),
                max_ms=float(a.max()), over_20_ms=int((a>20).sum()))


def check_actor(actor, p, u, flags, ticks, expected, sw, times):
    start = perf_counter_ns()
    batch = actor.batch(p,u,flags)
    batch_ms = (perf_counter_ns()-start)*1.e-6
    assert np.isnan(batch[:actor.h-1]).all()
    errors = dict(full=float(np.max(np.abs(batch[ticks]-expected))), prime=0., stream=0., truncated=0.)
    actor.reset()
    for k in range(actor.h):
        y = actor.update(p[k], u[k], flags[k])
        if k < actor.h-1:
            assert y is None
        else:
            errors["stream"] = float(np.abs(y-batch[k]).max())
    # No future samples supplied. The switch itself belongs to the next interval.
    anchors = sorted({16, len(p)//2, sw-1, sw, sw+1, sw+10, sw+49, sw+50, sw+125, len(p)-1})
    for k in anchors:
        if actor.h-1 <= k < len(p):
            actor.prime(p[:k],u[:k])
            y = actor.update(p[k],u[k],flags[k])
            errors["prime"] = max(errors["prime"], float(np.abs(y-batch[k]).max()))
    end = min(len(p), sw+51)
    trunc = actor.batch(p[:end],u[:end],flags[:end])
    errors["truncated"] = float(np.max(np.abs(trunc[actor.h-1:] - batch[actor.h-1:end])))
    # Measure hot calls contiguous across the actuation switch. Exclude file I/O, scoring and reset.
    begin = max(actor.h-1, min(sw-2, len(p)-32))
    actor.prime(p[:begin],u[:begin])
    for k in range(begin,min(len(p),begin+32)):
        start = perf_counter_ns()
        y = actor.update(p[k],u[k],flags[k])
        times.append(perf_counter_ns()-start)
        errors["stream"] = max(errors["stream"],float(np.max(np.abs(y-batch[k]))))
    assert max(errors.values()) < TOL_N, errors
    return batch[ticks], dict(max_abs_N=errors, batch_ms=batch_ms, single_call=stats(times[-32:]))


@torch.no_grad()
def main(key, d):
    assert __debug__ and not os.environ["CUDA_VISIBLE_DEVICES"] and torch.get_num_threads() == 1
    assert read(S/"decision.json")["decision_id"] == "IROS-D005" and not torch.cuda.is_initialized()
    assert not (d/"result.json").exists()
    cases = inventory()
    init, actors, times = {}, {}, {}
    for tag, args in METHODS.items():
        t = perf_counter_ns()
        actors[tag] = Sense(*args)
        init[tag] = (perf_counter_ns()-t)/1e6
        times[tag] = []
    nets = separate_reload()
    report = []
    groups = {}
    for panel, path, r in cases:
        with np.load(path/"trace.npz", allow_pickle=False) as trace:
            s, u, c = trace["sensor"].astype(float), trace["applied"], trace["control"]
            q, v, g = trace["qpos"], trace["qvel"], trace["signals"]
        n = len(s)
        assert n == len(c) == len(u) == r["decisions"]
        assert len(g) == r["steps"] and (n-1)*10 < len(g) <= n*10
        assert np.array_equal(s[1:,68:75], u[:-1,2:])
        assert np.allclose(s[:,-2], .02*np.arange(n), rtol=0, atol=1e-5)
        sw = r["sw"] if r["sw"] is not None else n
        flags = np.r_[False,np.maximum.accumulate(c[:-1,3] >= 4)]
        assert np.array_equal(flags, np.arange(n)>sw)
        p, prev = s[:,:52], s[:,52:75]
        ticks = np.arange(16,n)
        expected = offline(nets,p,prev,c,r["task"],ticks)
        scores = {}
        values = {}
        for tag, actor in actors.items():
            values[tag],scores[tag] = check_actor(actor,p,prev,flags,ticks,expected[tag],sw,times[tag])
        # Truth and judge fields are accessed solely for retrospective diagnostics.
        truth, masks = score_only(q,v,g,ticks,sw)
        for tag, pred in values.items():
            scores[tag].update(onset=delay(pred,truth),
                groups={name:metrics(pred[m],truth[m]) for name,m in masks.items()})
        label = panel+"_"+r["task"][:-2]+"_"+r["job"]["load"]
        groups.setdefault(label,[]).append((truth,values,masks))
        report.append(dict(panel=panel, key=path.name, root=r["root"], task=r["task"],
                           load=r["job"]["load"], trace=r["trace"], windows=len(ticks),
                           E12_data_parent=r["full"], peak_2ms_N=float(g[:,1].max()), scores=scores))
        put(d/"progress.json",status(key,0,checked=len(report),total=len(cases)))
    by_group = {}
    for label, rows in groups.items():
        by_group[label] = {}
        for part in ("moving","stopped","loaded","both"):
            target = np.vstack([t[m[part]] for t,y,m in rows])
            by_group[label][part] = {
                tag:metrics(np.vstack([y[tag][m[part]] for t,y,m in rows]),target) for tag in actors}
    put(d/"cases.json", report)
    put(d/"by_load_direction.json", by_group)
    maxima = {tag:{mode:max(a["scores"][tag]["max_abs_N"][mode] for a in report)
                    for mode in ("full","prime","stream","truncated")} for tag in actors}
    put(d/"result.json",status(key,0,verified=True,qualified=True,
        methods=list(actors), weights=WEIGHTS, histories=HISTORY, tolerance_N=TOL_N,
        max_abs_N=maxima, init_ms=init, latency={tag:stats(t) for tag,t in times.items()},
        trajectories=len(report), roots=len({a["root"] for a in report}),
        windows=sum(a["windows"] for a in report), by_group=sha(d/"by_load_direction.json"),
        cases=sha(d/"cases.json"), source={n:sha(S/n) for n in ("sense.py","sense_run.py")},
        note="Observer replay only. No E12 gain or real-time guarantee. Latency is the warm Python update call on one CPU thread, not a physical sensor delay. Cold reads share a process-local immutable cache. The first history minus one ticks return no estimate. Input recovery is causal. Each target is the preceding complete 20 ms force vector in initial body axes."))


if __name__ == "__main__":
    main(sys.argv[1],Path(sys.argv[2]))
