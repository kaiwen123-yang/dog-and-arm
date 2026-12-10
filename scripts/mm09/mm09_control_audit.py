"""Recompute the MM08 control audit in a repo checkout. Usage from repo root:
python scripts/mm09/mm09_control_audit.py [results/multimodal/mm08_20261210]
Read only, requires Python and numpy. No model, GPU or MuJoCo needed.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from statistics import median

import numpy as np


def require(test, detail):
    if not test:
        raise ValueError(detail)


def reason(row):
    return row["first_failure"]["reason"]


def metrics(rows):
    drifts = [r for r in rows if reason(r) == "operation_station_drift"]
    axes = Counter()
    for row in drifts:
        failure = row["first_failure"]
        xy = failure["station_error_m"] > 0.020
        yaw = failure["heading_error_deg"] > 2
        require(xy or yaw, row["id"])
        axes["both" if xy and yaw else "xy" if xy else "yaw"] += 1
    near = [r for r in rows if r["nearest_tcp_m"] < 0.1]
    return {
        "n": len(rows),
        "failure_counts": Counter(map(reason, rows)),
        "drift_which_limit": axes,
        "ik_failures_any": sum(r["ik_failures"] > 0 for r in rows),
        "terminal_median_s": median(r["substeps"] for r in rows) * 0.002,
        "drift_median_s": median(r["substeps"] for r in drifts) * 0.002 if drifts else None,
        "ended_before_s": {t: sum(r["substeps"] < 500*t for r in rows) for t in (3, 5, 8)},
        "terminal_minus_nearest_gt50mm": sum(
            r["first_failure"]["tcp_handle_m"] - r["nearest_tcp_m"] > .05 for r in rows),
        "nearest_lt_mm": {mm: sum(r["nearest_tcp_m"] < mm/1000 for r in rows)
                          for mm in (300, 200, 150, 100, 20)},
        "under100mm_tasks": Counter(r["task"] for r in near),
        "under100mm_seeds": Counter(r["seed"] for r in near),
        "under100mm_outcomes": Counter(map(reason, near)),
        "under100mm_cases": [r["id"] for r in sorted(near, key=lambda r: r["nearest_tcp_m"])],
    }


def hybrid(root, case):
    a = np.load(root / "examples" / case["id"] / "trace.npy", allow_pickle=False)
    require(a.shape == (case["paid"], 30), case["id"])
    start = int(np.flatnonzero(a[:, 1] == 2)[0])
    stop = int(np.flatnonzero(a[:, 1] == 10)[0])
    require(np.all((a[start:stop, 1] >= 2) & (a[start:stop, 1] < 10)), "stage order")
    return {
        "task": case["task"],
        "handoff_tick": int(a[start, 0]),
        "elapsed_s_to_tool_error_mm": {
            str(i/50): float(np.linalg.norm(a[start+i, 3:6])*1000) for i in (0, 25, 50, 100, 150, 255)
        },
        "max_arm_command_change": {
            str(i/50): float(abs(a[start+i, 20:26] - a[start, 20:26]).max()) for i in (1, 16)
        },
        "jaw_mm_after_1s": float(a[start + 50, 27] * 1000),
        "operation_ticks": stop-start,
        "base_cmd_and_clean_abs_max": float(abs(a[start:stop, [9, 10, 18, 19]]).max()),
        "full_peak_N": case["peak_force_N"],
        "decision_trace_peak_N": float(a[:, 28].max()),
    }


def audit(root):
    path = root / "cases.jsonl"
    with path.open(encoding="utf8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    by_id = {r["id"]: r for r in rows}
    require(len(by_id) == len(rows) == 11621, "MM08 case count or duplicate ID")
    g3 = [r for r in rows if r["id"].startswith("G3-dev-")]
    require(len(g3) == 3744 and all(
        r["split"] == "dev" and r["inherited"] == r["events"] == 2 and
        r["added"] == 0 and not r["new_grip"] and not r["official_score"] for r in g3
    ), "conditional panel mismatch")
    matched = {r["draw"] for r in g3}
    require(len(matched) == 128, "unexpected panels")
    grouped = {}
    for family in ("A", "B-local", "T-IK"):
        for rung in (4096, 16384, 65536, 131072):
            group = [r for r in g3 if r["family"] == family and r["rung"] == rung]
            for seed in (1801, 1802, 1803):
                draws = [r["draw"] for r in group if r["seed"] == seed]
                require(len(draws) == len(set(draws)) == (32 if rung == 4096 else 128), "duplicates")
                require(set(draws) <= matched, "draw mismatch")
            grouped[f"{family}-u{rung}"] = metrics(group)
    pairs = [(by_id[f"fork-{i:02}-teacher"], by_id[f"recovery-{i:03}"]) for i in range(48)]
    for a, b in pairs:
        require(a["first_boundary"] and all(
            a[k] == b[k] for k in ("first_boundary", "draw", "actor_sha")
        ), a["id"])
    qual = [r for r in rows if r["id"].startswith("qual-")]
    require(len(qual) == 256 and all(r["full_from_start"] for r in qual), "qualification")
    forces = {}
    for task in sorted(set(r["task"] for r in qual)):
        peaks = [r["peak_force_N"] for r in qual if r["task"] == task]
        require(len(peaks) == 64, task)
        forces[task] = dict(p50_p95_max_N=np.quantile(peaks, [.5, .95, 1.]).tolist(),
                            above5_N=sum(x > 5 for x in peaks))
    return {
        "cases_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "rows": len(rows), "unique_G3_draws": len(matched), "G3": grouped,
        "teacher_paired": {
            "old_success": sum(a["success"] for a, b in pairs),
            "v2_success": sum(b["success"] for a, b in pairs),
            "v2_fewer_substeps": sum(b["substeps"] < a["substeps"] for a, b in pairs),
            "v2_lower_peak": sum(b["peak_force_N"] < a["peak_force_N"] for a, b in pairs),
        },
        "whole_episode_force": forces,
        "hybrid_examples": {case: hybrid(root, by_id[case]) for case in ("hybrid-0", "hybrid-3")},
        "valid_newlabels": sum(r["valid_targets"] for r in rows if r["id"].startswith("newlabels-")),
        "valid_err": sum(r["valid_targets"] for r in rows if r["id"].startswith("err-")),
        "paid_err": sum(r["paid"] for r in rows if r["id"].startswith("err-")),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", type=Path, default=Path("results/multimodal/mm08_20261210"))
    print(json.dumps(audit(parser.parse_args().root), ensure_ascii=False, indent=2, allow_nan=False))
