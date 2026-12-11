"""Standalone J3 counts from a frozen supervised actor, independent of M3/M4."""
import json
import argparse
from collections import Counter
from pathlib import Path
from .contract import TASKS, check, sha, rollout
from .paired import digest, interval


def count(m, records):
    check(m["scope"]=="P" and m["window"]=="full","J3 is P-full only")
    check(m["split"] in ("dev","test") and m["seed"] in (2101,2102,2103),"split or seed")
    n=128 if m["split"]=="dev" else 512
    if n==512:
        check(sha(m["freeze"]) and m["single_use"] is True,"test not frozen")
    for key in ("parent","judge","dataset","actuator","budget","architecture","language_audit","split_audit"):
        check(sha(m[key]),key)
    check(set(m["policies"])=={"supervised"} and sha(m["policies"]["supervised"]),"supervised only")
    check(digest({k:v for k,v in m.items() if k!="manifest"})==m["manifest"],"manifest")
    check(len(m["starts"])==n and Counter(p["task"] for p in m["starts"].values())=={k:n//4 for k in TASKS},"unbalanced")
    starts=set()
    traces=set()
    hits=Counter()
    for r in records:
        k=r["initial"]
        check(k in m["starts"] and k not in starts and r["trace"] not in traces,"unknown or duplicate")
        check(all(r[f]==m["starts"][k][f] for f in ("parent_scene","task","instruction")),"unregistered")
        starts.add(k)
        traces.add(r["trace"])
        if rollout(r,m,"supervised"):
            hits[r["task"]]+=1
    check(len(starts)==n,"incomplete")
    p=sum(hits.values())
    return dict(seed=m["seed"],split=m["split"],n=n,passed=p,wilson95=interval(p,n),
                by_task={k:hits[k] for k in TASKS},J3_counts_only=p>=n//4)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest",type=Path)
    parser.add_argument("records",type=Path)
    args=parser.parse_args()
    with args.records.open() as f:
        print(json.dumps(count(json.loads(args.manifest.read_text()),map(json.loads,f)),indent=2))
