"""MM11 offline cohort check. Takes *audited* manifests from the independent runner.
Never launches training, acquires hardware, deletes files or infers missing trials.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re

CONFIG = Path(__file__).resolve().parents[2]/"config/mm11_joint.json"
C = json.loads(CONFIG.read_text())


def require(test, reason):
    if not test:
        raise ValueError(reason)


def obj_sha(obj):
    return hashlib.sha256(json.dumps(obj, separators=(",", ":"), sort_keys=True, allow_nan=False).encode()).hexdigest()


def valid_sha(x):
    return isinstance(x, str) and bool(re.fullmatch("[0-9a-f]{64}", x))


def interval(k, n):
    z = 1.959963984540054
    p = k/n
    d = 1+z*z/n
    a = p+z*z/(2*n)
    b = z*math.sqrt((p*(1-p)+z*z/(4*n))/n)
    return [round((a-b)/d, 6), round((a+b)/d, 6)]


def score(m, records, dev=None):
    split = m["split"]
    require(split in C["per_task"] and m["protocol"] == C["protocol"], "protocol")
    require(m["scope"] == C["policy_scope"] and m["audited"] is True, "input boundary")
    for key in ("recipe", "judge", "data_audit"):
        require(valid_sha(m[key]), key)
    seeds = set(map(str, C["seeds"]))
    require(set(m["packages"]) == seeds and all(valid_sha(x) for x in m["packages"].values())
            and len(set(m["packages"].values())) == len(seeds), "independent seed packages required")
    draws = m["draws"]
    n = C["per_task"][split]
    require(len(draws) == n*len(C["tasks"]) and all(isinstance(k, str) and k for k in draws)
            and Counter(draws.values()) == {k:n for k in C["tasks"]}, "draw balance")
    if split == "confirm":
        require(dev is not None and dev["split"] == "dev" and dev["level"] == "J2"
                and m["dev_score"] == obj_sha(dev), "freeze passed dev first")
        require(all(m[k] == dev[k] for k in ("judge", "packages", "recipe", "scope", "protocol")), "identity changed")
        require(set(draws).isdisjoint(dev["draws"]), "dev reuse")
    else:
        require(dev is None, "unexpected dev score")
    freeze = obj_sha(m)
    counts = {s: Counter({k:0 for k in C["tasks"]}) for s in seeds}
    progress = {s: Counter({k:0 for k in C["events"]}) for s in seeds}
    first_failures = {s:Counter() for s in seeds}
    seen, traces = set(), set()
    for r in records:
        s, d = str(r["seed"]), r["draw"]
        require((s, d) not in seen and s in seeds and d in draws and draws[d] == r["task"], "duplicate or foreign trial")
        seen.add((s, d))
        require(r["manifest"] == freeze and r["package"] == m["packages"][s], "unfrozen package")
        require(valid_sha(r["trace"]) and r["trace"] not in traces, "missing or reused receipt hash")
        traces.add(r["trace"])
        require(r["terminal"] is True and all(r[k] is False for k in
                ("truncated", "assisted", "reset", "privileged", "reference_replay"))
                and r["start_tick"] == r["inherited"] == 0, "unqualified rollout")
        e = r["events"]
        require(isinstance(e, list) and e == C["events"][:len(e)], "event order")
        success = len(e) == len(C["events"])
        require(r["full_from_start"] is success, "inconsistent result")
        if success:
            require(r["failure"] is None, "failure on success")
            counts[s][r["task"]] += 1
        else:
            require(isinstance(r["failure"], str) and r["failure"].strip(), "missing failure")
            first_failures[s][C["events"][len(e)] + "/" + r["failure"]] += 1
        progress[s].update(e)
    require(len(seen) == len(draws)*len(seeds), "missing outcomes")
    stats = {}
    for s in sorted(seeds):
        k, floor = sum(counts[s].values()), min(counts[s].values())
        stats[s] = dict(n=len(draws), full=k, tasks=counts[s], wilson95=interval(k, len(draws)),
                        task_wilson95={t:interval(counts[s][t], n) for t in C["tasks"]},
                        funnel=progress[s], failures=first_failures[s], all_tasks=floor > 0,
                        passed=split != "smoke" and k >= C[split]["min_total"] and floor >= C[split]["min_task"])
    if split == "confirm":
        level = "J3" if all(v["passed"] for v in stats.values()) else "CONFIRM_FAILED"
    elif all(v["passed"] for v in stats.values()):
        level = "J2"
    else:
        level = "J1" if sum(v["all_tasks"] for v in stats.values()) >= C["chain_seeds"] else "J0"
    return dict(**{k:m[k] for k in ("split", "protocol", "scope", "recipe", "packages", "judge")},
                manifest=freeze, draws=sorted(draws), stats=stats, level=level)


def read_obj(p):
    def unique(pairs):
        require(len(pairs) == len(dict(pairs)), "duplicate JSON key")
        return dict(pairs)
    return json.loads(p, object_pairs_hook=unique)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("manifest", type=Path)
    cli.add_argument("records", type=Path, help="One audited JSON object per row")
    cli.add_argument("--dev", type=Path, help="Frozen J2 score for confirmation only")
    a = cli.parse_args()
    try:
        with a.records.open() as f:
            result = score(read_obj(a.manifest.read_text()), (read_obj(x) for x in f),
                           read_obj(a.dev.read_text()) if a.dev else None)
        print(json.dumps(result, indent=2, sort_keys=True))
    except (ValueError, KeyError, TypeError, OSError) as exc:
        cli.error(str(exc))
