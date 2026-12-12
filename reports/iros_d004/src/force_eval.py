"""Independent D004 evaluation. No threshold fitting or model selection."""
import os
from collections import defaultdict
import numpy as np
import torch

from force_data import JOBS, HMAX, dataset, manifest, read, sha
from force_run import MODELS, SEEDS, parents, predict, put, reload_model, status
from force_panels import PANELS


def norm(a):
    return np.linalg.norm(a, axis=1)


def metrics(pred, truth):
    if len(pred) == 0:
        return dict(n=0)
    errors = norm(pred - truth)
    est, ref = norm(pred), norm(truth)
    valid = (est > 1e-6) & (ref > .5)
    cosine = (pred[valid] * truth[valid]).sum(1) / (est[valid]*ref[valid])
    angles = np.rad2deg(np.arccos(cosine.clip(-1, 1)))
    return dict(n=len(errors), vector_mean_N=float(errors.mean()),
                vector_p95_N=float(np.quantile(errors, .95)), over05=int((est>.5).sum()),
                over1=int((est>1.).sum()), direction_n=len(angles),
                angle_mean_deg=float(angles.mean()) if len(angles) else None)


def delay(pred, truth):
    """Signed onset comparison. Isolated alarms ending before the onset do not earn a lead."""
    def first(a):
        z = norm(a) > .5
        hits = np.flatnonzero(z[2:] & z[1:-1] & z[:-2])
        return int(hits[0]) if len(hits) else None
    t0, p0 = first(truth), first(pred)
    if t0 is None:
        return dict(eligible=False, false_alarm=p0 is not None)
    t = first(pred[t0:])
    report = dict(eligible=True, first_truth_tick=t0+HMAX-1, missed=t is None,
                  pretrigger=p0 is not None and p0 < t0)
    if t is not None:
        start = t0 + t
        if t == 0:
            above = norm(pred[:t0]) > .5
            while start and above[start-1]:
                start -= 1
        report.update(delay_ms=20*(start-t0))
    return report


def slice_metrics(predictions, y, masks):
    return {tag: {name: metrics(p[sel], y[sel]) for name, p in predictions.items()}
            for tag, sel in masks.items()}


def summarize(predictions, truth, meta):
    traces, index, pos = [], defaultdict(list), 0
    for r, masks in meta:
        end = pos + r["windows"]
        row = dict(**r)
        if end > pos:
            part = {k: v[pos:end] for k,v in predictions.items()}
            row["metrics"] = slice_metrics(part, truth[pos:end], masks)
            row["onset"] = {k: delay(v, truth[pos:end]) for k,v in part.items()}
            index[r["root"]].append((np.arange(pos, end), masks))
        traces.append(row)
        pos = end
    assert pos == len(truth)

    def combine(entries):
        idx = np.concatenate([i for i,_ in entries])
        masks = {k: np.concatenate([m[k] for _,m in entries]) for k in entries[0][1]}
        return slice_metrics({a:b[idx] for a,b in predictions.items()}, truth[idx], masks)

    by_root = {k: combine(v) for k,v in index.items()}
    overall = combine([x for group in index.values() for x in group])
    gains = {}
    for tag in overall:
        gains[tag] = {}
        for name in MODELS:
            delta = {root: v[tag]["analytic"]["vector_mean_N"] - v[tag][name]["vector_mean_N"]
                     for root,v in by_root.items() if v[tag][name]["n"]}
            values = list(delta.values())
            gains[tag][name] = dict(by_root_N=delta, better=sum(x>0 for x in values),
                                    worse=sum(x<0 for x in values), n=len(values),
                                    mean_gain_N=float(np.mean(values)) if values else None)
    return traces, by_root, overall, gains


@torch.no_grad()
def evaluate(key, d, panel, seed):
    source = "nominal" if panel == "reference" else panel
    t = JOBS/f"force-{source}-train-{seed}"
    r = read(t/"result.json")
    if r.get("failure"):
        put(d/"result.json", status(key, 0, seed=seed, failure=r["failure"]))
        return
    assert r["plan"] == sha(t/"force_plan.json") and r["seed"] == seed
    assert r["pid"] != os.getpid() and r["reload"]["pid"] != os.getpid()
    train = read(t/"force_plan.json")["parents"]
    rows = manifest(parents(panel, "dev"), "dev")
    assert all(a["split"] == "train" and a["partition"] == rows[0]["partition"] for a in train)
    for field in ("root", "trace", "design_root"):
        assert {a[field] for a in train}.isdisjoint(a[field] for a in rows)
    put(d/"validation_plan.json", dict(valid=rows, train_plan=r["plan"],
                                      weights={k:z["sha"] for k,z in r["models"].items()}))
    x, y, idx, meta = dataset(rows)
    if idx is None:
        put(d/"result.json", status(key, 0, seed=seed, failure="no_dev_windows", parents=rows))
        return
    truth = y.numpy().astype(float)
    predictions = dict(zero=np.zeros_like(truth), analytic=x["f"][idx].numpy().astype(float),
                       arm_analytic=x["arm_f"][idx].numpy().astype(float))
    for name in MODELS:
        expected = r["models"][name]["sha"]
        assert r["reload"]["verified"][name]["sha"] == expected
        model, z = reload_model(t/(name+".pt"), name, expected, r["plan"])
        assert z["seed"] == seed and z["final"] == r["models"][name]["final"]
        p = torch.cat([predict(model, x, batch, z) for batch in idx.split(512)])
        assert torch.isfinite(p).all()
        predictions[name] = p.numpy().astype(float)
    traces, roots, overall, gains = summarize(predictions, truth, meta)
    put(d/"cases.json", dict(traces=traces, by_root=roots))
    put(d/"result.json", status(key, 0, seed=seed, panel=panel, split="dev",
        train_sha=sha(t/"result.json"), plan=sha(d/"validation_plan.json"), cases=sha(d/"cases.json"),
        n_roots=len({a["root"] for a in rows}), scored_roots=len(roots), trajectories=len(rows),
        windows=len(y), e12_native=sum(int(a["full"]) for a in rows),
        peaks_2ms_N={a["key"]:a["peak_2ms_N"] for a in traces},
        note="Offline estimation only. E12 belongs to native data collection. No policy changes.",
        alignment="At tick k >= 16, mean of previous ten native force vectors rotated into starting body axes.",
        delay="Signed first run of three samples >0.5 N overlapping or following the first target run. Earlier isolated triggers recorded separately. 20 ms sample resolution.",
        direction="Mean angle conditional on reference norm >0.5 N and estimate norm >1e-6 N.",
        masks="Moving >50 mm/s and stopped <5 mm/s, all 80 previous substeps free in approach. Loaded = all 80 opening/holding after interpolation starts. Both = both fingers during the final 10 substeps.",
        by_window=overall, paired_gain_vs_analytic=gains))


def comparison(key, d):
    sources, values = {}, defaultdict(lambda: defaultdict(list))
    reference = None
    train_roots = None
    for panel in PANELS:
        receipt = JOBS/f"force-{panel}-summary"/"result.json"
        if read(receipt).get("failure"):
            put(d/"result.json", status(key, 0, failure="missing_panel", panel=panel))
            return
        sources[panel] = sha(receipt)
        source = "nominal" if panel == "reference" else panel
        for seed in SEEDS:
            e = JOBS/f"force-{panel}-eval-{seed}"
            r = read(e/"result.json")
            assert sha(e/"validation_plan.json") == r["plan"]
            plan = read(e/"validation_plan.json")
            if reference is None:
                reference = plan["valid"]
            assert plan["valid"] == reference
            tr = JOBS/f"force-{source}-train-{seed}"/"force_plan.json"
            assert sha(tr) == plan["train_plan"]
            train = read(tr)
            assert train["seed"] == seed and train["budget"] == 512 and train["batch"] == 128
            roots = {a["root"] for a in train["parents"]}
            if train_roots is None:
                train_roots = roots
            assert train_roots == roots and len(roots) == 4
            for tag, by_model in r["paired_gain_vs_analytic"].items():
                for model, z in by_model.items():
                    values[(tag,model)][panel].append(z["by_root_N"])
    result = defaultdict(dict)
    for (tag, model), arms in values.items():
        out = []
        for i, seed in enumerate(SEEDS):
            ref, motion, env, mixed = [arms[arm][i] for arm in PANELS]
            assert motion.keys() == env.keys() == mixed.keys() == ref.keys()
            paired = {root: dict(motion=motion[root]-ref[root], environment=env[root]-ref[root],
                                 joint=mixed[root]-ref[root],
                                 interaction=mixed[root]-motion[root]-env[root]+ref[root])
                      for root in ref}
            mean = {k: float(np.mean([v[k] for v in paired.values()]))
                    for k in ("motion","environment","joint","interaction")} if paired else {}
            out.append(dict(seed=seed, by_root_N=paired, root_mean_N=mean))
        result[tag][model] = out
    put(d/"result.json", status(key, 0, sources=sources, seeds=list(SEEDS),
        train_roots=sorted(train_roots), dev_roots=sorted({a["root"] for a in reference}),
        trajectories=len(reference), training_trajectories=dict(reference=4, motion=12, environment=12, mixed=36),
        definition="Positive changes indicate lower error than reference. Interaction = mixed gain minus motion and environment gains. Equal 512 x 128 budget per model. Four physical roots per split. Repeated windows and seeds are dependent.",
        measures=result))


def summary(key, d, panel):
    if panel == "comparison":
        comparison(key, d)
        return
    rows = []
    for seed in SEEDS:
        p = JOBS/f"force-{panel}-eval-{seed}"
        r = read(p/"result.json")
        assert r["seed"] == seed
        if r.get("failure"):
            put(d/"result.json", status(key, 0, failure=r["failure"], seed=seed))
            return
        assert sha(p/"cases.json") == r["cases"] and sha(p/"validation_plan.json") == r["plan"]
        rows.append(r)
    base = rows[0]
    assert all(r["peaks_2ms_N"] == base["peaks_2ms_N"] and r["windows"] == base["windows"] for r in rows)
    groups = {}
    for tag, arm in base["by_window"].items():
        groups[tag] = {}
        for name in arm:
            records = [r["by_window"][tag][name] for r in rows]
            if name not in MODELS:
                assert records.count(records[0]) == len(rows)
                groups[tag][name] = records[0]
            else:
                groups[tag][name] = dict(by_seed=records, paired_gain_N=[
                    r["paired_gain_vs_analytic"][tag][name]["mean_gain_N"] for r in rows])
    put(d/"result.json", status(key, 0, panel=panel, n_roots=base["n_roots"],
        scored_roots=base["scored_roots"], trajectories=base["trajectories"],
        windows=base["windows"], seeds=list(SEEDS), by_group=groups,
        note="Same development roots and overlapping windows shared by all seeds. Positive gain = lower mean error than analytical, averaging affected roots equally. No selection."))
