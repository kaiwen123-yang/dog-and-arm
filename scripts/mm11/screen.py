"""Create the first 15 fit tickets, or compare all five paired MM11 cohorts.
Input is a JSON object keyed by condition with manifest and records for each.
The resulting work orders must be registered in the on-site ledger before use.
"""
import argparse
from pathlib import Path
import json
from statistics import median
from joint_gate import C, obj_sha, require, score, read_obj


def initial():
    tickets = []
    for condition in C["controls"]:
        for seed in C["seeds"]:
            tickets.append(dict(condition=condition, seed=seed, updates=C["updates"][0],
                                split="smoke", scope=C["policy_scope"], protocol=C["protocol"]))
    return dict(fit=tickets, evaluation_count=len(tickets)*len(C["tasks"])*C["per_task"]["smoke"],
                max_eval_decisions=len(tickets)*len(C["tasks"])*C["per_task"]["smoke"]*C["max_episode_decisions"],
                max_decisions_by_pool=C["max_native_decisions"], config=obj_sha(C))


def rank(scores):
    v = list(scores["stats"].values())
    # Full completion first. Later milestones precede earlier ones.
    return [median(x["full"] for x in v), min(x["full"] for x in v), sum(x["full"] for x in v),
            min(min(x["tasks"].values()) for x in v)] + [
            z for event in reversed(C["events"][:-1])
            for z in (median(x["funnel"][event] for x in v), sum(x["funnel"][event] for x in v))]


def screen(data):
    require(set(data) == set(C["controls"]), "need all five controls")
    m0 = data["dense"]["manifest"]
    require(m0["split"] in ("smoke","dev"), "never tune on confirm")
    panels, cards, recipes, packages = {}, {}, set(), set()
    for name in C["controls"]:
        m, rows = data[name]["manifest"], data[name]["records"]
        require(m["condition"] == name and m["recipe"] not in recipes, "wrong or duplicate recipe")
        recipes.add(m["recipe"])
        require(packages.isdisjoint(m["packages"].values()), "same package in different conditions")
        packages.update(m["packages"].values())
        require(all(m[k] == m0[k] for k in ("draws","split","judge","data_audit","protocol","scope")), "unpaired conditions")
        result = score(m, rows)
        cards[name] = dict(rank=rank(result), level=result["level"], manifest=result["manifest"])
        panels[name] = {(str(x["seed"]),x["draw"]):int(x["full_from_start"]) for x in rows}
    order = sorted(C["controls"], key=lambda name:cards[name]["rank"], reverse=True)
    pairs = {}
    for seed in C["seeds"]:
        for task in ("all", *C["tasks"]):
            keys = [(str(seed),d) for d,t in m0["draws"].items() if task == "all" or t == task]
            diff, gains, losses = 0, 0, 0
            for key in keys:
                a,b,c,d = (panels[k][key] for k in ("routed_dense","routed_hybrid",
                                                     "routed_dense_contact","routed_hybrid_contact"))
                diff += d-b-c+a
                gains += d > a
                losses += d < a
            pairs[f"{seed}/{task}"] = dict(n=len(keys), interaction_pp=100*diff/len(keys),
                                           full_vs_routed_dense_rescues=gains, regressions=losses)
    return dict(cards=cards, order=order, top_ties=[x for x in order if cards[x]["rank"]==cards[order[0]]["rank"]],
                paired=pairs, caution="Descriptive. Preserve ties. No confirm, significance or exposure decision.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cohorts", type=Path)
    a = p.parse_args()
    print(json.dumps(screen(read_obj(a.cohorts.read_text())) if a.cohorts else initial(), indent=2))
