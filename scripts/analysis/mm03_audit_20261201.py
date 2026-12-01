"""Recompute the MM03 review from published case records; no simulation/training."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "results/multimodal/mm03_20261126"
OUT = ROOT / "results/planning/multimodal_mm04_20261201"
SOURCE = "53eff0aeec07abb06ab7cd840a352d3e277f8e07"
PHASES = ("approach_base", "settle", "reach_handle", "grasp", "open", "hold",
          "release", "retreat_arm", "post_release_hold", "stow", "retreat_base", "final")
METHODS = ("D23", "H9", "H9-WM")


def aggregate(rows):
    return dict(cases=len(rows), full_success=sum(bool(r.get("success")) for r in rows),
                ordered_event_total=sum(r.get("ordered_events", 0) for r in rows),
                max_events=max((r.get("ordered_events", 0) for r in rows), default=0),
                event_counts=dict(Counter(r.get("ordered_events", 0) for r in rows)),
                first_failure=dict(Counter((r.get("first_failure") or {}).get("reason", "none")
                                           for r in rows)),
                event_reached={p: sum(r.get("ordered_events", 0) > i for r in rows)
                               for i, p in enumerate(PHASES)})


def grouped(rows):
    return dict(all=aggregate(rows), by_method={m: aggregate([r for r in rows if r.get("method") == m])
                                               for m in METHODS})


def main():
    records = [json.loads(line) for line in (RUN / "physical_cases.jsonl").open()]
    rows = [r for r in records if r.get("lane") == "B" and
            re.fullmatch(r"rounds/r\d+/(collect|development|regression)", r.get("group", ""))]
    partitions = {
        "collect_pure": [r for r in rows if r["group"].endswith("/collect") and r["mode"] == "pure"],
        "collect_prefix": [r for r in rows if r["group"].endswith("/collect") and r["mode"] == "prefix"],
        "development": [r for r in rows if r["group"].endswith("/development")],
        "regression": [r for r in rows if r["group"].endswith("/regression")],
    }
    pure = [r for name, rr in partitions.items() if name != "collect_prefix" for r in rr]
    dev = partitions["development"]
    reg = partitions["regression"]
    key = lambda r: (r["round"], r["method"], r["seed"], r["scene"], r["side"], r["goal"])
    dev_by_key = {key(r): r for r in dev}
    pairs = [(dev_by_key[key(r)], r) for r in reg if key(r) in dev_by_key]
    disagreements = []
    for a, b in pairs:
        if a["ordered_events"] != b["ordered_events"]:
            disagreements.append(dict(key=key(a), development_events=a["ordered_events"],
                                      regression_events=b["ordered_events"],
                                      development_steps=a["physics_steps"], regression_steps=b["physics_steps"],
                                      development_failure=a["first_failure"], regression_failure=b["first_failure"]))
    prefix_groups = {}
    for g in range(6):
        rr = [r for r in partitions["collect_prefix"] if r["id"].endswith(f"_prefix_g{g}")]
        prefix_groups[str(g)] = dict(cases=len(rr), full_suffix_success=sum(r["success"] for r in rr),
                                    switch_phases=list(PHASES[2*g:2*g+2]),
                                    reached_student=sum(bool(r["prefix_reached"]) for r in rr))
    manifest = json.loads((RUN / "manifest.json").read_text())
    best = [{k: p[k] for k in ("method", "seed", "round", "full", "deploy", "low", "rank")}
            for p in manifest["best_packages"]]
    by_round = [dict(round=r, by_method={m: aggregate([x for x in dev if x["round"] == r and x["method"] == m])
                                        for m in METHODS}) for r in range(1, 105)]
    pairs_methods = defaultdict(dict)
    for r in dev:
        pairs_methods[(r["round"], r["seed"], r["scene"], r["side"], r["goal"])][r["method"]] = r
    differences = [d["H9-WM"]["ordered_events"]-d["H9"]["ordered_events"] for d in pairs_methods.values()]
    evidence = dict(source_commit=SOURCE, record_count=len(records),
                    calculation="scripts/analysis/mm03_audit_20261201.py",
                    scope="All published records parsed. Repeated rounds are not independent test conditions.",
                    partitions={k: grouped(v) for k, v in partitions.items()},
                    main_pure=aggregate(pure), prefix_groups=prefix_groups,
                    r104={k: grouped([r for r in rr if r["round"] == 104])
                          for k, rr in partitions.items()},
                    rounds=by_round, best_events=[r for r in pure if r["ordered_events"] >= 5],
                    best_packages=best, latest_best_round=max(p["round"] for p in best),
                    development_regression_comparison=dict(
                        pairs=len(pairs), event_count_disagreements=len(disagreements),
                        physics_step_disagreements=sum(a["physics_steps"] != b["physics_steps"] for a,b in pairs),
                        different_initial_qpos_qvel_hash=sum(a["initial_state_sha256"] != b["initial_state_sha256"] for a,b in pairs),
                        different_checkpoint_path=sum(a["checkpoint"] != b["checkpoint"] for a,b in pairs),
                        initial_hash_is_not_complete_solver_or_loaded_tensor_identity=True,
                        r104_disagreements=[d for d in disagreements if d["key"][0] == 104]),
                    h9_wm_minus_h9=dict(pairs=len(differences), more=sum(x>0 for x in differences),
                                       fewer=sum(x<0 for x in differences), equal=sum(x==0 for x in differences),
                                       event_sum_difference=sum(differences)),
                    formal=dict(executed=0, planned=324, candidate_freeze=manifest["candidate_freeze"],
                                new_blind_opened=manifest["new_blind_opened"]))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "review_evidence.json").write_text(json.dumps(evidence, ensure_ascii=False, indent=2)+"\n")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "svg.fonttype": "none"})
    fig, axes = plt.subplots(2, 1, figsize=(11.5, 7.2), sharex=True, layout="constrained")
    colors = {"D23": "#3274a1", "H9": "#d88616", "H9-WM": "#357f64"}
    for m in METHODS:
        axes[0].plot(range(1,105), [r["by_method"][m]["max_events"] for r in by_round],
                     color=colors[m], label=m, lw=1.5)
        axes[1].plot(range(1,105), [r["by_method"][m]["event_reached"]["settle"] for r in by_round],
                     color=colors[m], label=m, lw=1.5)
    for ax in axes:
        ax.axvspan(66,104,color="#888888",alpha=.10)
        ax.axvline(66,color="#777777",ls="--",lw=1)
        ax.grid(axis="y",alpha=.2); ax.spines[["top","right"]].set_visible(False)
    axes[0].set(ylabel="Most ordered events in 24 dev cases", ylim=(-.3,12.5))
    axes[0].annotate("H9 / seed 1702 / round 59\n10 of 12 events; retreat timeout", (59,10),
                     xytext=(29,11), arrowprops={"arrowstyle":"->","color":"#555"})
    axes[0].legend(ncol=3, loc="upper right")
    axes[1].set(ylabel="Cases completing settle (out of 24)", xlabel="Training round",xlim=(1,104))
    fig.suptitle("MM03: rare progress was not retained across 104 rounds",fontsize=15)
    fig.supxlabel("All 7,488 development runs failed the complete task. Shading: no recorded best-package update after round 66.",fontsize=9)
    dest=ROOT / "reports/figures"; dest.mkdir(exist_ok=True)
    fig.savefig(dest / "mm03_104_rounds_20261201.svg")
    print(json.dumps(dict(records=len(records),pure_runs=len(pure),pure_success=evidence["main_pure"]["full_success"],
                          pairs=len(pairs),disagreements=len(disagreements),best_events=len(evidence["best_events"]))))


if __name__ == "__main__":
    main()
