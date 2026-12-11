"""Same-data sibling comparison, one registered training seed per report.
Counts only. The independent recorder verifies hashes, isolation, and the physics.
"""
import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from .contract import TASKS,BOUNDS,sha,check,rollout


def digest(d):
    return hashlib.sha256(json.dumps(d,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()


def interval(k,n):
    z=1.95996398454
    p=k/n
    a=p+z*z/(2*n)
    d=1+z*z/n
    b=z*math.sqrt((p*(1-p)+z*z/(4*n))/n)
    return [round((a-b)/d,6),round((a+b)/d,6)]


def score(m,records):
    check(m["scope"] in ("P","O","O+"),"scope")
    check(m["window"] in BOUNDS and (m["window"]=="full" or m["scope"]=="P"),"cohort")
    check(m["split"] in ("dev","test"),"bad split")
    n=128 if m["split"]=="dev" else 512
    scale=n//128
    check(m["seed"] in (2101,2102,2103),"seed")
    roles=("supervised","stop_gradient","refined")
    check(set(m["policies"])==set(roles) and len(set(m["policies"].values()))==3 and
          all(sha(k) for k in m["policies"].values()),"distinct sibling packages")
    for k in ("parent","judge","dataset","actuator","budget","architecture","wm","critic","language_audit","gradient_audit","split_audit"):
        check(sha(m[k]),k)
    check(len(m["starts"])==n and Counter(s["task"] for s in m["starts"].values())=={t:n//4 for t in TASKS},"starts")
    if m["split"]=="test":
        check(sha(m["freeze"]) and m["single_use"] is True,"sealed test only")
    check(digest({k:v for k,v in m.items() if k!="manifest"})==m["manifest"],"manifest mismatch")
    buckets={k:{} for k in roles}
    traces=set()
    for r in records:
        role,k=r["role"],r["initial"]
        check(role in roles and k in m["starts"] and k not in buckets[role],"duplicate or unregistered")
        check(all(r[q]==m["starts"][k][q] for q in ("parent_scene","instruction","task")),"unpaired")
        check(r["trace"] not in traces,"reused trace")
        traces.add(r["trace"])
        rollout(r,m,role)
        buckets[role][k]=r
    check(all(len(v)==n for v in buckets.values()),"incomplete")
    def paired(base):
        ref=buckets["refined"]
        wins=sum(r["passed"] and not buckets[base][k]["passed"] for k,r in ref.items())
        losses=sum(not r["passed"] and buckets[base][k]["passed"] for k,r in ref.items())
        return dict(rescues=wins,regressions=losses,delta=wins-losses)
    result={}
    for k,b in buckets.items():
        p=sum(r["passed"] for r in b.values())
        result[k]=dict(n=n,passed=p,wilson95=interval(p,n),
            by_task={t:sum(r["passed"] for r in b.values() if r["task"]==t) for t in TASKS},
            force=sum(r["force_failure"] for r in b.values()),
            safety=sum(r["safety_failure"] for r in b.values()))
    a=result["refined"]
    bc=result["supervised"]["passed"]
    delta=paired("supervised")["delta"]
    gates={}
    if m["window"]=="settle_grasp":
        gates["J1_counts"]=a["passed"]>=100*scale and sum(a["by_task"][t] for t in TASKS[:2])>=40*scale and delta>=12*scale
    elif m["window"]=="grasp_release":
        gates["J2_counts"]=a["passed"]>=120*scale and a["force"]*100<=n
    elif m["scope"]=="P":
        gates["J3_counts"]=bc>=32*scale
        gates["S2_counts"]=a["passed"]>=(115 if scale==1 else 461) and delta>=8*scale
    elif m["scope"]=="O":
        gates["O_full_counts"]=a["passed"]>=(115 if scale==1 else 461)
        if n==512:
            gates["S3_nominal_counts"]=a["passed"]>=487 and min(a["by_task"].values())>=116 and a["safety"]==0
    target=12 if m["window"]=="settle_grasp" else 8 if m["window"]=="full" and m["scope"]=="P" else None
    return dict(scope=m["scope"],window=m["window"],seed=m["seed"],split=m["split"],stats=result,
                paired_vs_supervised=paired("supervised"),paired_vs_stopped=paired("stop_gradient"),
                gain_ceiling_conflict=target is not None and bc+scale*target>n,counts_only=gates,
                caution="No stage signoff. Check causal evidence, additional gates, all seeds and held-out partitions.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest",type=Path)
    p.add_argument("records",type=Path)
    a=p.parse_args()
    with a.records.open() as f:
        print(json.dumps(score(json.loads(a.manifest.read_text()),(json.loads(l) for l in f)),indent=2))
