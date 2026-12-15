"""Read-only COORD-02 audit. Python 3.10+ and NumPy. No simulation or network.

Pass a D54 run root or the coordination/ directory at cfce7c62. Prints JSON.
The reference-work reconstruction deliberately permits negative balances so
that a budget applied upstream of a gate cannot silently hide a shortfall.
"""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_bytes())


def require(ok, name):
    if not ok:
        raise ValueError(name)


def read_trace(directory, row):
    with np.load(directory / (row["id"] + ".npz"), allow_pickle=False) as f:
        x, door = f["x"], f["door"]
    require(x.shape == (row["obs_count"], 75) and door.shape[1] == 5, row["id"])
    require(np.isfinite(x).all() and np.isfinite(door).all(), row["id"])
    require(sha256(x.tobytes() + door.tobytes()).hexdigest() == row["trace_sha"], row["id"])
    require(np.all(np.diff(x[:, 0]) == 10), row["id"])
    return x


def budget(x):
    """Apply the candidate observer's accounting convention to the mixed reference."""
    z = x.astype(np.float64)
    delta = np.diff(z[:, 52:55], axis=0, prepend=np.zeros((1, 3)))
    work = -(z[:, 49:52] * delta).sum(1)
    cap = .012
    ledger = []
    for w in work:
        cap = min(.012, cap - max(0., w) + .6 * max(0., -w))
        ledger.append(cap)
    fired = np.flatnonzero(z[:, 70] > .0001)
    first = int(fired[0]) if len(fired) else None
    return dict(min_J=float(min(ledger)), mismatch_J=float(np.max(np.abs(z[:, 65] - ledger))),
                # First two fields below are only interpreted for gated laws.
                prior_logged_J=float(z[first-1, 65]) if first else None,
                prior_reference_J=float(ledger[first-1]) if first else None)


def history_stats(rows, traces):
    result = {}
    split_ids = []
    require(len(rows) == 24 and {r["env"] for r in rows} == set(range(20, 28)), "fit roots")
    for name, roots in (("fit", range(20, 26)), ("dev", range(26, 28))):
        keys = set()
        delays = Counter()
        future = 0
        for r in rows:
            if r["env"] not in roots:
                continue
            x = read_trace(traces, r)
            delays[20 * r["case"]["env"]["delay"]] += len(x) - 11
            future += len(x) - 16
            for i in range(11, len(x)):
                keys.add(sha256(x[i-11:i+1, 1:49].tobytes()).digest())
        split_ids.append(keys)
        result[name] = dict(windows=sum(delays.values()), distinct_history=len(keys),
                            windows_by_extra_delay_ms=dict(delays), valid_future=future)
    result["shared_history_count"] = len(split_ids[0] & split_ids[1])
    return result


def job_key(case):
    return "-".join((case["group"], case["task"], str(case["env"]["slot"]),
                     case["dr"], case["profile"], case["law"]))


def deduplicate(records):
    """Initial qpos, physical pre-open history and entire history are different keys."""
    result = dict(n=len(records), q0=len({r["initial"] for r in records}),
                  prefix=len({r["marks"]["0"] for r in records}),
                  trace=len({r["digest"] for r in records}))
    for label, ref in (("arm", "arm"), ("GA", "GA")):
        silent = [r for r in records if r.get("_silent") and r["law"] != ref and "_" + ref in r]
        result["silent_vs_" + label] = [sum(r["digest"] == r["_" + ref] for r in silent),
                                         sum(r["digest"] != r["_" + ref] for r in silent)]
    return result


def audit(root):
    raw = (root / "delivery").is_dir()
    plan_dir = root / ("delivery" if raw else "run")
    traces = root / ("snapshots" if raw else "traces")
    plan = read(plan_dir / "matrix.json")
    final = read(plan_dir / "complete.json")
    require(final["source"] == plan["source"] and final["state"] == "drained", "source")
    require(plan["source"] == "696675071a0fd55460ecd0cbca2b81982a3df906f904727cebf7207bd2a1fbe2", "revision")
    by_case = defaultdict(dict)
    matrix_ids = set()
    for stage, jobs in plan["jobs"].items():
        strict = 0
        for job in jobs:
            key = job_key(job)
            r = read(root / "receipts" / (key + ".json"))
            require(key not in matrix_ids and r["id"] == key and r["case"] == job, key)
            matrix_ids.add(key)
            require(r["pass_strict"] == (r["pass_p6"] and r["arm_min_rad"] >= 0), key)
            strict += r["pass_strict"]
            by_case[key.rsplit("-", 1)[0]][r["law"]] = r
        require(len(jobs) == final["batches"][stage]["count"] and
                strict == final["batches"][stage]["strict"], stage)
    require(len(matrix_ids) == 684, "matrix")
    out = {"source": plan["source"], "matrix": len(matrix_ids)}
    by_law = defaultdict(Counter)
    transfer = defaultdict(Counter)
    sustain_cases = {}
    arm = Counter()
    paired = Counter()
    changed = {}
    silent_change = {}
    pull = []
    load = []
    ablation = Counter()
    ledger = defaultdict(list)
    examples = {}
    records = []
    for key, methods in sorted(by_case.items()):
        data = {l: read_trace(traces, r) for l, r in methods.items()}
        for law, r in methods.items():
            record = r.copy()
            if law.startswith("G"):
                record["_silent"] = not np.any(data[law][:, 70] > .0001)
                for ref in ("arm", "GA"):
                    if ref in methods:
                        record["_" + ref] = methods[ref]["digest"]
            records.append(record)
        a, e = methods["GA"], methods["GE"]
        x = data["GE"]
        gate = x[:, 70] > .0001
        paired.update(n=1, GA=a["pass_strict"], GE=e["pass_strict"],
                      same_trace=a["digest"] == e["digest"], fired=int(gate.any()))
        if a["pass_strict"] != e["pass_strict"]:
            changed[key] = "GE" if e["pass_strict"] else "GA"
        if "arm" in methods:
            old, u = methods["arm"], data["arm"]
            same = old["digest"] == e["digest"]
            arm.update(n=1, same_prefix=old["marks"]["0"] == e["marks"]["0"],
                       same_first_observation=int(np.array_equal(u[0, 1:49], x[0, 1:49])),
                       same_first_tick=int(u[0, 0] == x[0, 0]),
                       gate_off_at_first=int(not gate[0]),
                       different_first_shift=int(not np.array_equal(u[0, 52:55], x[0, 52:55])),
                       never_fired=int(not gate.any()), never_fired_same_trace=int(not gate.any() and same),
                       old_pass=old["pass_strict"], GE_pass=e["pass_strict"])
            if not gate.any() and old["pass_strict"] != e["pass_strict"]:
                silent_change[key] = dict(arm_N=old["peak_N"], GE_N=e["peak_N"], failure=e["failure"])
        if e["group"] == "ablation":
            for law, r in methods.items():
                by_law[law].update(n=1, passed=r["pass_strict"], same_GE=r["digest"] == e["digest"])
            if e["profile"] == "sustain" and e["env"] in (45, 46):
                sustain_cases[key] = {
                    law: dict(passed=methods[law]["pass_strict"], end_s=.002*methods[law]["steps"],
                              gap_mm=methods[law]["tcp_mm"])
                    for law in ("GA", "GE", "GD", "GB", "Gno_coord", "Gplain", "Gstructured")}
            pred = data["Gpredict_only"]
            require(pred.shape == x.shape, key)
            diff = np.flatnonzero(np.any(pred != x, axis=0)).tolist()
            ablation.update(only_col71_changed=diff == [71], fired=int(gate.sum()),
                            predicted_gt_1mN=int((gate & (np.abs(pred[:, 71]) > .001)).sum()))
        for law in ("GE", "GA", "E"):
            if law not in methods:
                continue
            y = budget(data[law])
            y["passed"] = methods[law]["pass_strict"]
            ledger[law].append(y)
            if law == "GE" and key in ("ablation-push25-45-both-sustain",
                                       "long_load-push25-42-both-constant"):
                examples[key] = y
        if e["group"] == "transfer":
            for law, r in methods.items():
                transfer[r["task"] + "_" + law].update(n=1, passed=r["pass_strict"])
                if r["task"] == "pull60" and r["pass_strict"]:
                    transfer[r["task"] + "_" + law].update({key: 1})
                    if law.startswith("G"):
                        transfer[r["task"] + "_" + law].update(
                            active_when_passed=int((data[law][:, 70] > .0001).sum()))
        if e["task"] == "pull60" and e["profile"] == "sustain":
            old, u = methods["arm"], data["arm"]
            twins = by_case[key.removesuffix("sustain") + "release"]
            require(all(r["branch"] is None and twins[l]["branch"] is None and
                        r["digest"] == twins[l]["digest"] for l, r in methods.items()), key)
            pull.append(dict(root=e["env"], GE_fail=e["failure"], GE_active=int(gate.sum()),
                             GE_end_ms=2*(e["steps"]-e["opening"]), split_ms=2*e["off_tick"],
                             arm_end_ms=2*(old["steps"]-old["opening"]),
                             arm_external_peak_Nm=old["applied_peak_Nm"],
                             first_arm_mm=(1000 * u[0, 52:55]).tolist(),
                             first_GE_mm=(1000 * x[0, 52:55]).tolist()))
        if e["group"] == "long_load":
            p = e["case"]["env"]
            load.append(dict(root=e["env"], torque_minus_friction_Nm=p["torque_Nm"]-p["friction_Nm"],
                             failures=Counter(r["failure"] for r in methods.values())))
    stats = {}
    for law, rows in ledger.items():
        stats[law] = dict(n=len(rows), deficit=sum(r["min_J"] < -1e-6 for r in rows),
                          deficit_passed=sum(r["min_J"] < -1e-6 and r["passed"] for r in rows),
                          max_mismatch_J=max(r["mismatch_J"] for r in rows))
        if law.startswith("G"):
            stats[law]["before_gate_below_9mJ"] = sum(
                r["prior_logged_J"] is not None and r["prior_logged_J"] < .009 for r in rows)
    fit = read(plan_dir / "fitdata.json")["rows"]
    out["dedup"] = {"all": deduplicate(records)}
    for field in ("profile", "law", "profile_law"):
        groups = defaultdict(list)
        for r in records:
            k = r[field] if field in ("profile", "law") else r["profile"] + "/" + r["law"]
            groups[k].append(r)
        out["dedup"][field] = {k: deduplicate(rows) for k, rows in sorted(groups.items())}
    out.update(GA_GE=paired, winner_on_disagreement=changed, arm_GE=arm,
               disagreement_without_gate=silent_change, ablation=by_law,
               prediction_head=ablation, reference_work=stats, examples=examples,
               transfer=transfer, sustain_cases=sustain_cases,
               pull_sustain=pull, permanent_load=load, fitdata=history_stats(fit, traces))
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(json.dumps(audit(parser.parse_args().root), indent=2, allow_nan=False))
