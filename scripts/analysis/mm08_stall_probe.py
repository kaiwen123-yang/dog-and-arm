#!/usr/bin/env python3
"""Audit retained MM07 A/C development reach timeouts. NumPy and the standard library only.

Example:
  python scripts/analysis/mm08_stall_probe.py --root /root/autodl-tmp/mm07-20261203 \
    --out /root/autodl-tmp/mm08-20261210/audit/stall
Writes cases.jsonl and summary.json outside the baseline. Missing data are null/unknown.
The geometric signal is handle minus TCP in TCP axes, not the P6 commanded position.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
from statistics import median

import numpy as np

ABI = "MM07-stall-observation-v1"
PATTERN = re.compile(r"^panels/(A|C)/(170[123])/u(131072|262144|524288)/(dev128|fast)/([0-9]{4})$")
NAMES = ("approach_base", "settle", "pregrasp", "approach_arm", "grasp", "open", "hold",
         "release", "retreat_arm", "post_release_hold", "stow", "retreat_base", "final", "complete")
STANDOFF = {"pull": .080, "push": .105}
# Pinned public receipts, not a claim about the current contents on D54.
EXPECTED = {"fast": 546, "dev128": 2201}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def label(i):
    return NAMES[i] if 0 <= i < len(NAMES) else "unknown"


def longest(mask, dt):
    starts = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(np.int8)))
    if not len(starts):
        return 0.
    t = np.r_[0., np.cumsum(dt)]
    return float(np.max(t[starts[1::2]] - t[starts[::2]]))


def probe(case, directory, window_s):
    ep = directory / "episode"
    missing = case["unknown_fields"]
    notes = case["issues"]
    n = case["decisions"]
    if not isinstance(n, int) or n < 1:
        missing.append("paid_decisions")
        return

    def arr(key, width=None, state=False, kind="number"):
        path = ep / (key + ".npy")
        if path.resolve() != path:
            missing.append(key)
            notes.append(f"{key}: linked input")
            return None
        if not path.is_file():
            missing.append(key)
            return None
        try:
            a = np.load(path, mmap_mode="r", allow_pickle=False)
            if a.ndim != (1 if width is None else 2) or (width and a.shape[1] != width):
                raise ValueError("shape")
            if len(a) != n + int(state):
                raise ValueError("row count")
            if kind == "text":
                if a.dtype.kind not in "US":
                    raise ValueError("not a text array")
            elif a.dtype.kind not in "buif" or not np.isfinite(a).all():
                raise ValueError("not finite numeric values")
            elif kind == "bit" and not np.all((a == 0) | (a == 1)):
                raise ValueError("not a binary mask")
            return np.asarray(a)
        except (ValueError, OSError, TypeError, EOFError) as err:
            notes.append(f"{key}: {err}")
            missing.append(key)
            return None

    def phase(key, col, divisor):
        direct = arr(key)
        if direct is not None and (not np.all(direct == np.rint(direct)) or
                                   direct.min() < 0 or direct.max() > divisor):
            notes.append(f"{key}: invalid phase")
            direct = None
        alternate = None
        if oracle is not None:
            raw = oracle[:, col] * divisor
            if np.allclose(raw, np.rint(raw), atol=2e-5, rtol=0) and raw.min() >= 0 and raw.max() <= divisor:
                alternate = np.rint(raw).astype(int)
        if direct is not None and alternate is not None and not np.array_equal(direct, alternate):
            notes.append(f"{key}: disagrees with oracle")
            return None
        case[key + "_source"] = key if direct is not None else ("oracle" if alternate is not None else None)
        return direct.astype(int) if direct is not None else alternate

    oracle = arr("oracle", 25)
    judge = phase("judge_phase", 16, 12)
    shadow = phase("shadow_phase", 17, 13)
    high = arr("high9_valid", kind="bit")
    transition = arr("valid_transition", kind="bit")
    reason = arr("invalid_reason", kind="text")
    expert = arr("expert9", 9)
    actual = arr("high9_applied", 9)
    obj = arr("object_state", 5, state=True)
    t = arr("t", state=True)
    steps = arr("substeps")
    if steps is not None and (np.any(steps < 1) or np.any(steps > 10) or np.any(steps != np.rint(steps))):
        notes.append("substeps: bad physical interval count")
        steps = None
    if t is None and steps is not None:
        t = np.r_[0., np.cumsum(steps) * .002]
        case["time_source"] = "substeps"
    elif t is not None:
        case["time_source"] = "t"
    if t is not None:
        dt = np.diff(t)
        if np.any(dt <= 0) or np.any(dt > .020001) or (steps is not None and
                not np.allclose(dt, .002 * steps, atol=1e-7, rtol=0)):
            notes.append("timestamps disagree with physical intervals")
            t = None
    if judge is None:
        return
    reach = judge == 2
    if not reach.any() or not reach[-1] or np.any(np.diff(judge) < 0):
        notes.append("no ordered terminal reach_handle span")
        return
    case["reach_rows"] = int(reach.sum())
    if high is not None:
        case["reach_high9_valid_rows"] = int(high[reach].sum())
        case["last_high9_valid"] = bool(high[-1])
        if transition is not None and expert is not None:
            valid = high.astype(bool) & transition.astype(bool) & np.isfinite(expert).all(axis=1)
            case["reach_valid_target_rows"] = int(valid[reach].sum())
            if shadow is not None:
                case["valid_by_shadow_in_reach"] = dict(Counter(label(i) for i in shadow[reach & valid]))
    if reason is not None and high is not None:
        case["invalid_reasons_in_reach"] = dict(Counter(str(v) for v in reason[reach & (high == 0)]))
    if shadow is not None:
        case["last_pre_action_shadow"] = label(int(shadow[-1]))
        case["ever_pregrasp_in_reach"] = bool(np.any(shadow[reach] == 2))
        case["ever_approach_arm_in_reach"] = bool(np.any(shadow[reach] == 3))
        case["shadow_rows_in_reach"] = dict(Counter(label(i) for i in shadow[reach]))
        if oracle is not None and np.any(reach & (shadow == 2)):
            case["pregrasp_peak_good_at_control_samples_s"] = float(oracle[reach & (shadow == 2), 19].max())
    if t is None:
        return
    case["reach_elapsed_at_control_samples_s"] = float(dt[reach].sum())
    if shadow is not None:
        case["shadow_duration_by_pre_action_samples_s"] = {
            label(k): float(dt[reach & (shadow == k)].sum()) for k in np.unique(shadow[reach])}
    cutoff = max(float(t[-1] - window_s), float(t[:-1][reach][0]))
    weight = np.maximum(0., t[1:] - np.maximum(t[:-1], cutoff)) * reach
    window = weight > 1e-8
    if not window.any():
        notes.append("empty time window")
        return
    case["last_window_observed_s"] = float(weight[window].sum())
    if high is not None:
        case["last_window_high9_valid_fraction"] = float(np.average(high[window], weights=weight[window]))
    if actual is not None:
        arm = actual[window, 2:8]
        if len(arm) > 1:
            case["last_window_arm_step_abs_mean_normalized"] = float(np.abs(np.diff(arm, axis=0)).mean())
        if high is not None and expert is not None:
            active = window & (high == 1)
            if active.any():
                case["last_window_valid_arm_label_mae_normalized"] = float(
                    np.abs(actual[active, 2:8] - expert[active, 2:8]).mean())
    relative = None
    if obj is not None:
        relative = obj[:-1, 2:5]
        case["distance_source"] = "object_state[:,2:5]"
        case["terminal_boundary_distance_mm"] = float(1000 * np.linalg.norm(obj[-1, 2:5]))
        if oracle is not None and not np.allclose(relative, oracle[:, 11:14], rtol=0, atol=1e-6):
            notes.append("object_state disagrees with oracle geometry")
            return
    elif oracle is not None:
        relative = oracle[:, 11:14]
        case["distance_source"] = "oracle[:,11:14]"
    if relative is None:
        return
    distance = np.linalg.norm(np.asarray(relative, dtype=np.float64), axis=1)
    near = np.abs(distance - STANDOFF[case["side"]]) <= .015
    w = distance[window] * 1000.
    case.update(last_window_median_distance_mm=float(np.median(w)),
                last_window_distance_span_mm=float(np.ptp(w)),
                last_window_net_closure_mm=float(w[0] - w[-1]),
                last_window_in_band_fraction=float(np.average(near[window], weights=weight[window])),
                last_window_signed_tcp_z_median_mm=float(np.median(relative[window, 2]) * 1000),
                last_window_tcp_xy_median_mm=float(np.median(np.linalg.norm(relative[window, :2], axis=1)) * 1000),
                min_reach_distance_mm=float(1000 * distance[reach].min()),
                longest_in_band_s=longest(near & reach, dt))
    k = int(np.flatnonzero(~(near & reach))[-1] + 1) if np.any(~(near & reach)) else 0
    case["ending_in_band_s"] = float(dt[k:].sum())


def summary(rows):
    def tri(key):
        return dict(Counter("unknown" if r["status"] == "inconsistent" or r.get(key) is None
                            else str(r[key]).lower() for r in rows))
    out = dict(cases=len(rows), status=dict(Counter(r["status"] for r in rows)),
               shadow_at_last_pre_action=tri("last_pre_action_shadow"),
               pregrasp_seen=tri("ever_pregrasp_in_reach"), approach_seen=tri("ever_approach_arm_in_reach"),
               shadow_failure=tri("shadow_failure"), last_high9_valid=tri("last_high9_valid"))
    for k in ("pregrasp_peak_good_at_control_samples_s", "reach_high9_valid_rows", "reach_valid_target_rows",
              "last_window_median_distance_mm", "last_window_distance_span_mm", "last_window_net_closure_mm",
              "last_window_in_band_fraction", "ending_in_band_s", "longest_in_band_s",
              "last_window_high9_valid_fraction", "last_window_valid_arm_label_mae_normalized"):
        values = [r[k] for r in rows if r["status"] != "inconsistent" and r.get(k) is not None]
        out[k] = {"known": len(values), "median": median(values) if values else None}
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True, help="read-only MM07 run directory containing runs/panels")
    p.add_argument("--out", type=Path, required=True, help="new output directory outside the MM07 source")
    p.add_argument("--window-s", type=float, default=1.)
    opts = p.parse_args()
    root, out = opts.root.resolve(), opts.out.resolve()
    if root in [out, *out.parents] or not np.isfinite(opts.window_s) or opts.window_s <= 0:
        p.error("use a separate output directory and a positive finite window")
    if not (root / "runs/panels").is_dir():
        p.error("no runs/panels found under --root")
    out.mkdir(parents=True, exist_ok=True)
    for name in ("cases.jsonl", "summary.json"):
        if (out/name).exists() or (out/name).is_symlink():
            p.error(f"{name} already exists; use a fresh --out")
    rows, errors, groups = [], [], defaultdict(list)
    checked = 0
    for scope in ("dev128", "fast"):
        for path in sorted((root/"runs/panels").glob(f"[AC]/170[123]/u*/{scope}/[0-9][0-9][0-9][0-9]/result.json")):
            ident = path.parent.relative_to(root/"runs").as_posix()
            match = PATTERN.fullmatch(ident)
            if not match:
                continue
            family, seed, u, panel, draw_index = match.groups()
            try:
                if path.resolve() != path:
                    raise ValueError("refusing linked source")
                raw = read(path)
                if (raw.get("id") != ident or raw.get("controller") != "oracle" or
                        raw.get("origin") != "frame0" or raw.get("split") != "development"):
                    raise ValueError("identity or development-split mismatch")
                checked += 1
                failure = raw.get("first_failure") or {}
                if failure.get("reason") != "timeout:reach_handle":
                    continue
                if raw.get("side") not in STANDOFF or raw.get("goal") not in (15, 25):
                    raise ValueError("unknown task")
                row = dict(id=ident, family=family, seed=int(seed), updates=int(u), panel=panel,
                           draw_index=int(draw_index), side=raw["side"], goal=raw["goal"],
                           actor_sha=raw.get("actor_sha"), source_revision=raw.get("source_revision"),
                           decisions=raw.get("paid_decisions"), shadow_failure=raw.get("shadow_failure", "unknown") or "none",
                           first_shadow_failure_step=raw.get("first_shadow_failure_step"),
                           judge_terminal_distance_m=failure.get("tcp_handle_m"),
                           unknown_fields=[k for k in ("shadow_failure", "first_shadow_failure_step", "actor_sha",
                                                       "source_revision", "paid_decisions") if k not in raw], issues=[])
                try:
                    probe(row, path.parent, opts.window_s)
                except (TypeError, ValueError, OSError, IndexError, FloatingPointError) as exc:
                    row["issues"].append(f"probe: {exc}")
                row["status"] = ("inconsistent" if row["issues"] else
                                 "partial" if row["unknown_fields"] else "complete")
                rows.append(row)
                groups[(family, seed, u, scope, row["side"], str(row["goal"]))].append(row)
            except (ValueError, TypeError, OSError, KeyError) as exc:
                errors.append({"id": ident, "error": str(exc)})
    counts = Counter(r["panel"] for r in rows)
    report = dict(schema=ABI, root=str(root), window_s=opts.window_s, examined_development_rows=checked,
                  selected_reach_timeouts=len(rows), selection_counts=dict(counts), selection_errors=errors,
                  public_reference_commit="77a5b9d3ff68c0b93a5355285a4df1eeca489d07",
                  public_expected_timeout_counts=EXPECTED,
                  coverage_matches_public_counts=dict(counts) == EXPECTED and not errors,
                  complete_array_cases=sum(r["status"] == "complete" for r in rows),
                  interpretation=[
                      "Only development A/C fast and dev128, u131072/262144/524288. Do not pool: fast reuses dev128 draws.",
                      "Unknown or absent fields are unmeasured. Inconsistent cases do not contribute metrics. Count match alone does not prove case identity.",
                      "Reach is judge index 2. Shadow indices 2/3 are pregrasp/approach_arm. Samples are pre-action at 20 ms.",
                      "First shadow failure comes from result.json. Valid target rows are eligible only, not learner sample counts.",
                      "Band is Euclidean distance to handle within 15 mm of 80/105 mm pull/push. Durations use decision intervals.",
                      "TCP-frame coordinates are not handle-frame coordinates. No stored P6 Arm.position or exact 3 mm tracking test.",
                      "Last-window statistics cannot establish copycat or gate causality. A controlled replay is still needed."],
                  by_panel={k: summary([r for r in rows if r["panel"] == k]) for k in EXPECTED},
                  by_family_seed_update_panel_task={"/".join(k): summary(v) for k, v in sorted(groups.items())})
    with (out/"cases.jsonl").open("x", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    with (out/"summary.json").open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")
    print(json.dumps({k: report[k] for k in ("examined_development_rows", "selected_reach_timeouts",
                                            "selection_counts", "coverage_matches_public_counts")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
