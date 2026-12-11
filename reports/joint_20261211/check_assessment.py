"""Read-only replication of assessment_checks.md from pinned MM07, MM09 and MM10 records."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median, quantiles

ROOT = Path(__file__).resolve().parents[2] / "results" / "multimodal"


def done(files):
    for path in sorted(files):
        with path.open() as stream:
            for line in stream:
                row = json.loads(line)
                if row["receipt"]["verdict"] == "done":
                    yield row


def check(ok, name):
    if not ok:
        raise ValueError(name)


def navigation(base):
    historic = json.loads((base / "mm07_20261203/panels.json").read_text())
    old = [historic[f"panels/A/{n}/u524288/final"] for n in (1701, 1702, 1703)]
    nav = {k: {} for k in ("none", "xy", "yaw", "both", "handle")}
    fusion = {k: {} for k in ("filter", "front", "lidar")}
    weights = set()
    for a in done((base / "mm09_20261210/batches").glob("*/receipts.jsonl")):
        name = a["receipt"]["job"]
        if any(name.startswith("fusion-"+k+"-") for k in fusion):
            r = a["result"]
            group, draw = name.split("-")[1], r["draw"]
            check(group == r["vision"]["fusion"] and draw not in fusion[group], name)
            check(r["origin_tick"] == r["inherited"] == 0 and r["split"] == "diagnostic", name)
            weights.add(r["vision"]["weights"])
            fusion[group][draw] = r["events"]
        if not name.startswith("E0-"):
            continue
        r = a["result"]
        group, draw = name.split("-")[1], r["draw"]
        check(group == r["vision"]["replace"] and draw not in nav[group], name)
        check(r["origin_tick"] == r["inherited"] == 0 and r["split"] == "diagnostic", name)
        weights.add(r["vision"]["weights"])
        nav[group][draw] = r["events"] >= 2
    check(len(weights) == 1 and all(len(x) == 32 and x.keys() == nav["none"].keys()
                                   for x in (*nav.values(), *fusion.values())), "MM09 unpaired")
    classes = Counter((nav["xy"][i], nav["yaw"][i]) for i in nav["both"])
    paired = {}
    for event, level in (("approach",1), ("settle",2)):
        wins = {k:{d for d,n in v.items() if n >= level} for k,v in fusion.items()}
        table = {"counts": {k:len(s) for k,s in wins.items()}}
        for a,b in (("filter","front"), ("filter","lidar"), ("front","lidar")):
            table[a+"->"+b] = dict(rescues=sorted(wins[b]-wins[a]),
                                    regressions=sorted(wins[a]-wins[b]),
                                    both=len(wins[a]&wins[b]), neither=32-len(wins[a]|wins[b]))
        paired[event] = table
    return dict(mm07_A=[(r["settled"], r["n"]) for r in old],
                mm09_fusion=paired,
                mm09_settled={k: sum(x.values()) for k, x in nav.items()},
                mm09_xy_yaw={str(k): n for k,n in classes.items()})


def stats(xs):
    deciles = quantiles(xs, n=10, method="inclusive")
    return [min(xs), deciles[0], median(xs), deciles[-1], max(xs)]


def compare(folder):
    k, combos, audit, diagnostics = [], Counter(), {}, {}
    for a in done(folder.glob("*/receipts.jsonl")):
        s, r = a["spec"], a["result"]
        name = s["name"]
        if s["kind"] == "visual_test":
            audit[name] = dict(n=r["n"], trajectories=r["trajectories"], mean=r["mean"], p95=r["p95"])
        if name.startswith("targeted-closed-"):
            group = name.rsplit("-", 1)[0]
            v = diagnostics.setdefault(group, Counter())
            for i, label in enumerate(["attempts","approach","settle","reach","grasp"]):
                v[label] += int(r["events"] >= i)
            v["full"] += int(r["full_from_start"])
        if name.startswith("panel-gru-K-") and s["stage"] == 0:
            k.append(r)
            combos["pilot"] += int(s.get("system") == "H")
            combos["estimated"] += int(bool(s.get("estimated")))
            combos["interpolation"] += int(s.get("mode") in (1, 5, 7))
    check(len(k)==1280 and len(audit)==15, "unexpected MM10 cohort")
    wheel = [r for r in k if r["failure"] == "wheel_support_or_tilt"]
    fields = {key: stats([r["first_failure"][key] for r in wheel]) for key in
              ("step", "tilt_deg", "station_error_m", "tcp_handle_m")}
    fields["ik_fallback"] = stats([r["ik_fallback"] for r in wheel])
    return dict(K_failures=Counter(x["failure"] for x in k),
                K_initial_inputs=combos, support_min_p10_median_p90_max=fields,
                min_handle_p95=min(audit, key=lambda name:audit[name]["p95"][1]),
                targeted_strict=audit["targeted-audit-recapture-strict"], closed=diagnostics)


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--base", type=Path, default=ROOT)
    args.add_argument("--mm10-batches", type=Path)
    a = args.parse_args()
    metrics = navigation(a.base)
    metrics.update(compare(a.mm10_batches or a.base / "mm10_replan_20261211/batches"))
    print(json.dumps(metrics, indent=2, sort_keys=True))
