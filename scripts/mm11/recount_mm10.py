"""Rebuild the MM10 receipt tables. Stdlib only. Works offline on a pinned checkout."""
import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SNAPSHOT = "377938e5b0c9246d6e9b3c1adc3dd39856c56a2d"
TASKS = ["pull15", "pull25", "push15", "push25"]
COLS = "approach settle reach grip open hold release retreat_arm post_release_hold stow retreat_base final".split()


def check(ok, context):
    if not ok:
        raise ValueError(str(context))


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(obj):
    return sha(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode())


def git(kind, data):
    return hashlib.sha1(f"{kind} {len(data)}\x00".encode() + data).digest()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--batches", type=Path, default=ROOT / "results/multimodal/mm10_replan_20261211/batches")
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    index = json.loads((Path(__file__).with_name("mm10_trees.json")).read_text())
    paths = sorted(args.batches.glob("*/receipts.jsonl"))
    check([p.parent.name for p in paths] == [k for k, v in index], "expected the pinned batch list")
    audit, seen, done = Counter(), set(), set()
    panels = defaultdict(Counter)
    task_grips, draws = defaultdict(Counter), defaultdict(set)
    cohorts, reasons, actor = defaultdict(Counter), defaultdict(Counter), {}
    samples, retries = [], []
    for p, (_, tree) in zip(paths, index):
        payload = p.read_bytes()
        check(git("tree", b"100644 receipts.jsonl\x00" + git("blob", payload)).hex() == tree, p)
        audit["bytes"] += len(payload)
        lo, hi = map(int, p.parent.name.split("-"))
        check(lo == len(seen)+1, p)
        for line in payload.splitlines():
            item = json.loads(line)
            seq, r, s, t = (item[x] for x in ("seq", "receipt", "spec", "result"))
            check(seq == len(seen)+1 and r["token"] not in seen, seq)
            seen.add(r["token"])
            check(digest(r) == item["digest"] and digest(s) == r["spec_sha"], seq)
            check(sha((json.dumps(t, ensure_ascii=False)+"\n").encode()) == r["evidence_sha"], seq)
            check(r["job"] == s["name"], seq)
            job = s["name"]
            audit[r["verdict"]] += 1
            audit["paid"] += r["paid"]
            for col in ("steps", "updates", "imagined", "warp_steps", "physical_commands"):
                audit[col] += t.get(col, 0)
            last = t.get("at")
            if r["verdict"] != "done":
                retries.append(job)
                continue
            check(job not in done, job)
            done.add(job)
            if job.startswith("panel-gru-"):
                model, entry = s["model"], s["stage"]
                group = (model, entry)
                check(t["task"] in TASKS and entry == t["inherited"] and entry in (0, 2), seq)
                check(t["draw"] not in draws[group] and t["actor_sha"] == actor.setdefault(model, t["actor_sha"]), seq)
                draws[group].add(t["draw"])
                m = panels[group]
                m["n"] += 1
                for idx, col in enumerate(COLS):
                    m[col] += int(entry <= idx < t["events"])
                m["full"] += int(t["full_from_start"])
                if t["new_grip"]:
                    task_grips[group][t["task"]] += 1
                    if entry == 0:
                        samples.append(dict(seq=seq, batch=p.parent.name, model=model, **{k:t[k] for k in
                                      ("task", "draw", "force_peak", "first_failure")}))
                reasons[f"{model}/{entry}"][str(t["failure"])] += 1
            elif s["kind"] in {"b0", "b1", "rl_eval", "force", "dagger"} and not job.startswith("accept-"):
                key = "repair-stage-"+str(s["stage"]) if s["kind"] == "dagger" else job.rsplit("-", 1)[0]
                g = cohorts[key]
                g["n"] += 1
                for idx, col in enumerate(COLS):
                    g[col] += int(t["inherited"] <= idx < t["events"])
                for col in ("early", "revoked", "truncated", "full_from_start"):
                    g[col] += int(bool(t.get(col)))
                g["outcome_pass"] += int(t["outcome"] == "pass")
                g["pass_truncated"] += int(t["outcome"] == "pass" and t.get("truncated", False))
                g["load_or_grip_failure"] += int(t.get("failure") == "grip_base_handle_or_load_limit")
                g["full_"+t["task"]] += int(t["full_from_start"])
        check(hi == len(seen), p)
    check(len(panels) == 66 and all(len(d) == 128 and d == next(iter(draws.values())) for d in draws.values()), "paired panels")
    check(set(retries) <= done and len(seen) == 19931, "incomplete snapshot")
    sums = defaultdict(Counter)
    args.out.mkdir(exist_ok=True, parents=True)
    with (args.out/"panels.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["package", "actor_sha", "inherited", "n", *["new_"+k for k in COLS], "full_from_start", *["new_grip_"+k for k in TASKS]])
        for key, m in sorted(panels.items()):
            model, entry = key
            sums[model.split("-")[1]+"/"+str(entry)].update(m)
            writer.writerow([model, actor[model], entry, m["n"], *[m[k] for k in COLS], m["full"], *[task_grips[key][k] for k in TASKS]])
    report = dict(source=SNAPSHOT, batches=len(paths), attempts=len(seen), audit=audit, last_at=last, retries=retries,
                  note="Only newly reached events count. outcome_pass depends on the job type. Shared dev draws are repeated.",
                  panel_sums=sums, frame0_grasps=samples, failures=reasons, cohorts=cohorts)
    (args.out/"scorecard.json").write_text(json.dumps(report, indent=2, sort_keys=True)+"\n")
    print(len(seen), dict(audit), last, "frame0_grasps", len(samples))


if __name__ == "__main__":
    main()
