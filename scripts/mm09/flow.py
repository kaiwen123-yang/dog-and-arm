"""Offline MM09 decision functions and MM08 replay, no worker, simulator or side effects.

python scripts/mm09/flow.py > results/planning/mm09_20261210/replay.json
The caller must atomically reserve work and seal panel manifests before using votes.
"""
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PLAN = ROOT / "results/planning/mm09_20261210/registration.json"
TASKS = ("pull15", "pull25", "push15", "push25")


def require(ok, what):
    if not ok:
        raise ValueError(what)


def digest(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True).encode()).hexdigest()


def score(rows, cohort, version):
    """One terminal unassisted development panel after teacher settle, never a formal score."""
    require(len(rows) == 128 and len({r["draw"] for r in rows}) == 128, "panel size or duplicates")
    require(Counter(r["task"] for r in rows) == Counter({t: 32 for t in TASKS}), "balance")
    keys = {(r["family"], r["seed"], r["rung"], r["actor_sha"]) for r in rows}
    require(len(keys) == 1 and cohort and version, "identity")
    family, seed, rung, actor = keys.pop()
    require(actor and len(actor) == 64, "weight missing")
    for r in rows:
        require(r["panel"] == "G3" and r["split"] == "dev" and r["terminal"] is True
                and r["inherited"] == 2 and 2 <= r["events"] <= 12
                and r["added"] == r["events"] - 2
                and r["new_grip"] == (r["events"] >= 4)
                and not any(r[k] for k in ("assisted", "official_score", "physical_commands",
                                          "full_from_start", "residual_sha"))
                and 0 <= r["nearest_tcp_m"] < float("inf"), "bad G3 row")
    return dict(family=family, seed=seed, rung=rung, actor_sha=actor, cohort=cohort,
                panel=digest(sorted((r["draw"], r["task"]) for r in rows)), version=version,
                n=len(rows), grip=sum(r["new_grip"] for r in rows),
                per_task={t: sum(r["task"] == t and r["new_grip"] for r in rows) for t in TASKS},
                reach=sum(r["events"] >= 3 for r in rows),
                progress=sum(r["nearest_tcp_m"] < .02 for r in rows),
                near_200=sum(r["nearest_tcp_m"] < .20 for r in rows))


def plateau(series):
    """MM08 predicate, plus stronger checks of matched evaluations."""
    if len(series) < 3:
        return False
    window = series[-3:]
    key = ("family", "seed", "cohort", "version", "panel")
    if len({tuple(s[k] for k in key) for s in window}) != 1 or any(s["n"] != 128 for s in window):
        return False
    return all(a["rung"] < b["rung"] and b["grip"] - a["grip"] < 2
               and b["reach"] - a["reach"] < 4 and b["progress"] - a["progress"] < 4
               for a, b in zip(window, window[1:]))


def nominations(scores):
    """Candidates for a fresh G3 confirmation. Does not authorize or read confirmation data."""
    groups = defaultdict(dict)
    for s in scores:
        require(set(s["per_task"]) == set(TASKS) and sum(s["per_task"].values()) == s["grip"]
                and all(0 <= v <= 32 for v in s["per_task"].values()), "invalid counts")
        if s["n"] != 128 or s["grip"] < 103 or min(s["per_task"].values()) < 22:
            continue
        k = tuple(s[i] for i in ("family", "version", "panel", "rung"))
        old = groups[k].setdefault(s["seed"], s["actor_sha"])
        require(old == s["actor_sha"], "two actors for one seed")
    return [dict(family=k[0], version=k[1], panel=k[2], rung=k[3], actors=g)
            for k, g in sorted(groups.items()) if len(set(g.values())) >= 2]


def pilot(grips):
    require(isinstance(grips, int) and 0 <= grips <= 16, "need a completed train16")
    return "scale_dev" if grips >= 14 else "replay_codec_hold_and_relabel"


def route(series, fallbacks, claimed=()):
    """One local decision. Global gates are separate. A spent fallback cannot enqueue itself."""
    if not series or series[-1]["n"] != 128:
        return ["finish_dev_panel"]
    last = series[-1]
    out = []
    if last["grip"] >= 32:
        out.append("approach_residual_pilot")
    if last["grip"] >= 103 and min(last["per_task"].values()) >= 22:
        out.append("replicate_or_nominate")
    elif plateau(series):
        out.extend(fallbacks[last["family"]])
    else:
        out.append("next_bounded_rung")
    return list(dict.fromkeys(item for item in out if item not in claimed))


def run_state(*, ready, leases, producers, unclassified, stop=False, publish_pending=False):
    """Counts exclude the publication outbox. Never infer completion from an empty queue."""
    if stop:
        return "drain" if leases or producers else "paused"
    if ready:
        return "dispatch"
    if leases or producers:
        return "wait_for_evidence"
    if unclassified:
        return "resolve_blocked_dependencies"
    return "science_closed_publish_pending" if publish_pending else "closed"


def replay():
    plan = json.loads(PLAN.read_text())
    src = ROOT / "results/multimodal/mm08_20261210"
    raw = (src / "cases.jsonl").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == plan["source_cases_sha256"], "changed source")
    batches = defaultdict(list)
    for line in raw.splitlines():
        r = json.loads(line)
        if r.get("panel") == "G3" and r["rung"] in (16384, 65536, 131072):
            batches[(r["family"], r["seed"], r["rung"])].append(r)
    report, finals = [], []
    for path in sorted((src / "advance/history").glob("*.json")):
        family, seed = path.stem.rsplit("-", 1)
        series = []
        for ref in json.loads(path.read_text()):
            rung = ref["rung"]
            meta = src / "advance/models" / family / seed / f"u{rung}.json"
            data = json.loads(meta.read_text())
            s = score(batches.pop((family, int(seed), rung)), data["data"], "MM08")
            require(s["actor_sha"] == data["sha256"] and all(ref[k] == s[k] for k in
                    ("n", "grip", "reach", "progress", "per_task", "cohort", "rung")), "history mismatch")
            series.append(s)
        require(plateau(series), "expected matched plateau")
        finals.append(series[-1])
        report.append(dict(family=family, seed=seed, plateau=True, history=series,
                           proposed=route(series, plan["mm08_fallbacks"])))
    require(not batches and len(report) == 9 and len({x["panel"] for x in finals}) == 1, "incomplete replay")
    jobs = sorted({job for item in report for job in item["proposed"]})
    return dict(mode="offline replay only, no launch", matched_rows=9*3*128, branches=report,
                unique_work_types=jobs, nominations=nominations(finals),
                proposed_state=run_state(ready=len(jobs), leases=0, producers=0, unclassified=0))


if __name__ == "__main__":
    print(json.dumps(replay(), indent=2, sort_keys=True))
