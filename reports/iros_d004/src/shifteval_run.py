"""Read-only transfer of locked D004 estimators to the shift_dev action panel.

Usage: python -B shifteval_run.py shifteval-summary <jobdir>
Writes only derived evidence in the new job directory. No optimizer and no physical jobs.
"""
from collections import defaultdict
import os
from pathlib import Path
import sys

import numpy as np
import torch

from force_data import JOBS, SRC, TASKS, dataset, manifest, read, sha
from force_eval import delay, metrics
from force_run import MODELS, SEEDS, parents, put, status
from force_sensitivity import checked, check_split, models

ACTIONS = ("reference", "wrist_lead", "low_outboard_brake", "high_inboard_ramp")
NOVEL = ACTIONS[2:]
SOURCES = ("nominal", "mixed")


def collect():
    rows, excluded, aliases, native, seen = [], [], {}, {}, {}
    for task in TASKS:
        for action in ACTIONS:
            key = f"domain-shift_dev-{task}-00-mix_mid_{action}"
            directory = JOBS/key
            receipt = JOBS.parent/"receipts"/(key+".json")
            if not receipt.exists():
                # Missing qualification may legitimately prevent dispatch. Never turn a
                # running, failed or unsealed physical issue into a scientific zero.
                if (directory/"issued.json").exists():
                    excluded.append(dict(key=key, reason="issued_without_verified_receipt"))
                else:
                    excluded.append(dict(key=key, reason="not_dispatched_check_action_qualification"))
                continue
            result = checked(key)
            if not result.get("trace"):
                excluded.append(dict(key=key, reason=result.get("failure") or "no_trace"))
                continue
            # Verify each condition before de-duplicating identical physical histories.
            row = manifest([key], "shift_dev")[0]
            config = result["config"]
            assert row["load"] == "mid" and config["arm_profile"] == action
            assert config["heldout_action"] == (action in NOVEL)
            assert config["delay_substeps"] == 0
            native[key] = dict(profile=action, task=task, root=row["root"], full=row["full"],
                               failure=row["failure"], physics_steps_in_parent=row["steps"],
                               factor_verified=result.get("factor_verified"),
                               arm_verified=result.get("arm_verified"),
                               config=config, trace=row["trace"])
            prior = seen.get(row["trace"])
            if prior is not None:
                assert row["root"] == prior["root"] and row["full"] == prior["full"]
                aliases[key] = prior["key"]
                continue
            seen[row["trace"]] = row
            rows.append(row)
    assert len(native)+len(excluded) == 16 and len(rows)+len(aliases) == len(native)
    assert len({r["partition"] for r in rows}) <= 1
    return rows, excluded, aliases, native


def calculate(predictions, y, meta, native):
    profiles = defaultdict(list)
    by_case = {}
    offset = 0
    for row, masks in meta:
        name = row["key"]
        profile = native[name]["profile"]
        stop = offset + row["windows"]
        trace = dict(windows=row["windows"], peak_2ms_N=row["peak_2ms_N"], profile=profile,
                     full=row["full"], failure=row["failure"], root=row["root"])
        by_case[name] = trace
        if stop != offset:
            active = np.arange(offset, stop)
            profiles[profile].append((name, active, masks))
            profiles["all"].append((name, active, masks))
            if profile in NOVEL:
                profiles["novel_combinations"].append((name, active, masks))
            trace["scores"] = {model: {tag:metrics(p[active[m]], y[active[m]])
                                         for tag,m in masks.items()} for model,p in predictions.items()}
            trace["onset"] = {model:delay(p[active], y[active]) for model,p in predictions.items()}
        offset = stop
    assert offset == len(y)
    totals, paired = {}, {}
    for group, traces in profiles.items():
        totals[group], paired[group] = {}, {}
        for tag in traces[0][2]:
            indices = np.concatenate([idx[mask[tag]] for _,idx,mask in traces])
            totals[group][tag] = {model:metrics(p[indices], y[indices]) for model,p in predictions.items()}
            by_root = defaultdict(list)
            for name,idx,mask in traces:
                if mask[tag].any():
                    by_root[native[name]["root"]].append(idx[mask[tag]])
            paired[group][tag] = {}
            for model in MODELS:
                values = []
                for seed in SEEDS:
                    gain = {}
                    for root, slices in by_root.items():
                        ids = np.concatenate(slices)
                        nom, mix = [predictions[f"{s}_{model}_{seed}"][ids] for s in SOURCES]
                        gain[root] = float(np.mean(np.linalg.norm(nom-y[ids], axis=1) -
                                                   np.linalg.norm(mix-y[ids], axis=1)))
                    values.append(dict(seed=seed, root_gain_N=gain, roots=len(gain),
                                       improved=sum(x>0 for x in gain.values()),
                                       worsened=sum(x<0 for x in gain.values()),
                                       equal_root_gain_N=float(np.mean(list(gain.values()))) if gain else None))
                paired[group][tag][model] = values
    return by_case, totals, paired


@torch.no_grad()
def main(key, d):
    assert __debug__ and key == "shifteval-summary" and d == JOBS/key
    assert not (d/"result.json").exists() and os.environ["CUDA_VISIBLE_DEVICES"] == ""
    assert torch.get_num_threads() == 1 and not torch.cuda.is_initialized()
    dec = read(SRC/"decision.json")
    assert dec["decision_id"] == "IROS-D004" and not dec["formal_tests"]
    rows, excluded, aliases, native = collect()
    admission = dict(planned=16, executed=len(native), excluded=excluded, aliases=aliases,
                     unique_traces=len(rows), independent_roots=len({r["root"] for r in rows}),
                     native_E12_within_executed=sum(int(v["full"]) for v in native.values()),
                     native_E12_distinct=sum(int(r["full"]) for r in rows),
                     unverified_motion=[k for k,v in native.items() if v["arm_verified"] is False])
    put(d/"native.json", native)
    if not rows:
        put(d/"result.json", status(key, 0, failure="no_verified_shift_rows", **admission))
        return
    train = {s:manifest(parents(s, "train"), "train") for s in SOURCES}
    checks = {s:check_split(train[s], rows) for s in SOURCES}
    assert {r["root"] for r in train["nominal"]} == {r["root"] for r in train["mixed"]}
    development = manifest(parents("nominal", "dev"), "dev")
    checks["dev"] = check_split(development, rows)
    put(d/"shift_plan.json", dict(rows=rows, train=train, native=sha(d/"native.json"),
                                   split_checks=checks, admission=admission, targets=list(ACTIONS)))
    x, y, idx, meta = dataset(rows)
    if idx is None:
        put(d/"result.json", status(key, 0, failure="no_shift_windows", **admission))
        return
    truth = y.numpy().astype(float)
    pred = dict(analytic=x["f"][idx].numpy().astype(float),
                arm_analytic=x["arm_f"][idx].numpy().astype(float),
                zero=np.zeros_like(truth))
    weights = {}
    for source in SOURCES:
        for seed, name, checksum, prediction in models(source, train[source], x, idx):
            tag = f"{source}_{name}_{seed}"
            pred[tag] = prediction
            weights[tag] = checksum
            put(d/"progress.json", status(key, 0, reloaded=len(weights), source=source, seed=seed))
    assert len(weights) == len(SEEDS)*len(MODELS)*len(SOURCES)
    cases, scores, gains = calculate(pred, truth, meta, native)
    put(d/"cases.json", cases)
    put(d/"scores.json", scores)
    put(d/"gains.json", gains)
    evidence = {file:sha(d/file) for file in ("native.json","shift_plan.json","cases.json",
                                                "scores.json","gains.json")}
    focus = {group: {tag:dict(analytic=scores[group][tag]["analytic"],
                             nominal=[scores[group][tag][f"nominal_body9_{s}"] for s in SEEDS],
                             mixed=[scores[group][tag][f"mixed_body9_{s}"] for s in SEEDS],
                             paired_gain=gains[group][tag]["body9"])
                      for tag in ("moving","loaded","all")} for group in scores}
    put(d/"result.json", status(key, 0, **admission, evidence=evidence, seeds=list(SEEDS),
                                weights=weights, n_reloaded=len(weights), windows=len(y), body9=focus,
                                note="Read-only estimator transfer on new development roots. Positive paired gain means lower vector error with mixed training. Counts of native E12 belong to collection, never the estimator. Unissued conditions are missing. Duplicate traces are excluded from scores. Profiles describe requests. See native.json for realized changes. Mid friction and within-environment parameters only. No formal test."))


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]))
