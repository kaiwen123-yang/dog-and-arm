"""Recompute published MM04 receipts; run no simulator, optimizer, or hardware.

This review deliberately executes only the old pure ``transitions`` function
extracted with AST. Its synthetic counterexample is evidence of source behavior,
not an assertion that AutoDL's unexported replay arrays were inspected.
"""
import argparse
import ast
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

SOURCE = "7f7ca3392f0d5150159ed767b7b269c9b9e55e6a"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def aggregate(rows):
    return {
        "cases": len(rows),
        "success": sum(x["passed"] == "True" for x in rows),
        "event_histogram": dict(sorted(Counter(int(x["events"]) for x in rows).items())),
        "reached_events_1_to_12": [sum(int(x["events"]) >= n for x in rows) for n in range(1, 13)],
        "first_failure": dict(Counter(x["failure"] for x in rows).most_common()),
        "physics_substeps_from_case_receipts": sum(int(x["steps"]) for x in rows),
        "teacher_steps_from_case_receipts": sum(int(x["teacher"]) for x in rows),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = args.root
    source = root / "results/multimodal/mm04_20261201"
    output = args.output or root / "results/planning/multimodal_mm05_20261202/review_evidence.json"
    with (source / "cases.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    status = json.loads((source / "status.json").read_text())
    formal = json.loads((source / "F/formal.json").read_text())
    assert len({x["path"] for x in rows}) == len(rows), "Duplicate case receipt path"
    by_section = defaultdict(list)
    for row in rows:
        by_section[row["section"]].append(row)
    formal_rows = by_section["F_formal"]
    assert len(formal_rows) == formal["denominator"] == len(formal["cases"])
    formal_by_path = {x["path"]: x for x in formal_rows}
    for case in formal["cases"]:
        row = formal_by_path[case["result"]]
        assert int(row["events"]) == len(case["events"])
        assert (row["passed"] == "True") == case["success"]
        assert int(row["steps"]) == case["physics_steps"]
    groups = defaultdict(list)
    for row in formal_rows:
        groups[row["method"]].append(row)
    paid = {}
    for method in ("M-BC", "M-RL", "r59"):
        selected = [v for k, v in status["paid_control_and_updates"]["D"].items()
                    if f"/{method}/" in k]
        item = {field: sum(v.get(field, 0) for v in selected) for field in
                ("control_intervals", "teacher_intervals", "student_transitions", "episodes", "physics_substeps")}
        item["teacher_fraction_of_control_intervals"] = item["teacher_intervals"] / item["control_intervals"]
        update_names = sorted(set().union(*(v.get("paid_updates", {}).keys() for v in selected)))
        item["paid_updates"] = {key: sum(v.get("paid_updates", {}).get(key, 0) for v in selected)
                                for key in update_names}
        paid[method] = item
    partial = {}
    for method in ("M-BC", "M-RL", "r59"):
        selected = [x for x in by_section["D_training"]
                    if x["method"] == method and x["source"] == "frame0"]
        partial[method] = {
            "frame0_episodes": len(selected),
            "failure_off_control_grid": sum(bool(x["failure"]) and int(x["steps"]) % 10 != 0 for x in selected),
            "all_failures": sum(bool(x["failure"]) for x in selected),
            "max_events": max(int(x["events"]) for x in selected),
        }
    code_path = root / "scripts/multimodal/mm04_de_learning.py"
    node = next(n for n in ast.parse(code_path.read_text()).body
                if isinstance(n, ast.FunctionDef) and n.name == "transitions")
    namespace = {"np": np, "GAMMA": .99}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(code_path), "exec"), namespace)
    synthetic = [dict(s=[i], b=[0], act=[0], r=r, s1=[i + 1], b1=[0], label=[0],
                      valid=True, source="student", complete=i != 2, terminal=i == 2)
                 for i, r in enumerate((.01, .01, -2.))]
    result = namespace["transitions"](synthetic)
    counterexample = {
        "scope": "Original pure function on synthetic rows; no physical simulation or training",
        "input_reward": [.01, .01, -2.], "input_complete": [True, True, False],
        "input_terminal": [False, False, True],
        "output": {key: value.tolist() for key, value in result.items()},
        "interpretation": "Partial true terminal disappears; preceding records retain nonzero bootstrap discounts",
    }
    assert len(result["reward"]) == 2 and (result["discount"] > 0).all()
    assert (result["reward"] > 0).all()
    hashes = {str(p.relative_to(root)): digest(p) for p in
              [source / "cases.csv", source / "status.json", source / "F/formal.json", code_path]}
    document = {
        "schema": "MM05-MM04-review-evidence-v1", "source_commit": SOURCE,
        "source_sha256": hashes, "unique_case_paths": len(rows),
        "scope": "All published MM04 CSV rows and formal case objects; AutoDL raw replay arrays not loaded",
        "section_counts_and_case_substeps": {key: {"cases": len(value), "substeps": sum(int(x["steps"]) for x in value)}
                                             for key, value in by_section.items()},
        "case_receipt_physics_substeps": sum(int(x["steps"]) for x in rows),
        "case_substep_scope": "Does not include every recovery, branch, diagnostic or model-probe integration cost",
        "formal": aggregate(formal_rows), "formal_by_method": {key: aggregate(value) for key, value in groups.items()},
        "D_paid": paid, "D_frame0_off_grid": partial,
        "terminal_counterexample": counterexample,
        "new_training_updates": 0, "new_physics_substeps": 0, "hardware_motion_commands": 0,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(document, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"output": str(output), "cases": len(rows), "formal": document["formal"]["cases"],
                      "success": document["formal"]["success"], "D_frame0_off_grid": partial}, ensure_ascii=False))


if __name__ == "__main__":
    main()
