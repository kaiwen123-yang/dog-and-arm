"""Paired sensor ablation. No simulation or model training. Inputs are audited summaries."""
import json
import argparse
import math
from collections import Counter
from pathlib import Path
from .contract import TASKS,sha,check

CELLS={"W":(False,False),"WC":(True,False),"WL":(False,True),"WCL":(True,True)}
METRICS=("approach","settle","grasp","complete","wrong_arm","collision")


def sensor_jobs(per_task=32):
    return [{"sensor":name,"body_camera":c,"body_lidar":l,"wrist_rgbd":True,
             "same_odometry":True,"same_parents":True,"rollouts":4*per_task}
            for name,(c,l) in CELLS.items()]


def line_information(normal,tangent_constraint=False):
    """Rank of translation-only measurement rows at fixed yaw in a planar local frame."""
    a,b=normal
    if not math.isfinite(a+b) or math.hypot(a,b)<1e-12:
        raise ValueError("normal")
    a,b=a/math.hypot(a,b),b/math.hypot(a,b)
    return dict(rank=2 if tangent_constraint else 1,normal=(a,b),
                invisible_translation=None if tangent_constraint else (-b,a))


def compare(rows,per_task=32):
    check(type(per_task) is int and per_task>0,"sample count")
    buckets={c:{} for c in CELLS}
    traces=set()
    common=None
    for row in rows:
        c=row["sensor"]
        check(c in CELLS,"unknown sensor")
        k=row["initial"]
        check(sha(k) and k not in buckets[c] and row["task"] in TASKS,"trial identity")
        check(sha(row["trace"]) and row["trace"] not in traces and row["audited"] is True,"trace")
        traces.add(row["trace"])
        identity=tuple(row[x] for x in ("seed","odometry","controller","training_set","split","actuator","evaluation"))
        check(type(row["seed"]) is int and row["split"] in ("dev","test","robust") and
              all(sha(row[f]) for f in ("controller","odometry","training_set","actuator","evaluation","instruction")),"missing identity")
        if common is None:
            common=identity
        check(identity==common,"unmatched ablation")
        check(row["body_camera"] is CELLS[c][0] and row["body_lidar"] is CELLS[c][1]
              and row["wrist_rgbd"] is True,"sensor exposure")
        check(all(type(row[m]) is bool for m in METRICS),"boolean outcomes")
        values=[row[m] for m in METRICS[:4]]
        check(values==sorted(values,reverse=True),"event ordering")
        buckets[c][k]=row
    for c,group in buckets.items():
        check(set(group)==set(buckets["W"]),"unpaired starts")
        check(Counter(r["task"] for r in group.values())=={t:per_task for t in TASKS},"unbalanced")
        check(all(group[k]["task"]==buckets["W"][k]["task"] and
                  group[k]["instruction"]==buckets["W"][k]["instruction"] for k in group),"different task or text")
    results={}
    for task in ("all",*TASKS):
        keys=[k for k,r in buckets["W"].items() if task=="all" or r["task"]==task]
        entry=results[task]=dict(n=len(keys))
        for m in METRICS:
            v={c:sum(group[k][m] for k in keys) for c,group in buckets.items()}
            counts={}
            for c in ("WC","WL","WCL"):
                counts[c]=dict(gained=sum(buckets[c][k][m] and not buckets["W"][k][m] for k in keys),
                               lost=sum(not buckets[c][k][m] and buckets["W"][k][m] for k in keys))
            entry[m]=dict(counts=v,paired_vs_wrist=counts,
                          interaction_pp=100*(v["WCL"]-v["WC"]-v["WL"]+v["W"])/len(keys))
    return results


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--records",type=Path)
    a=p.parse_args()
    print(json.dumps(compare([json.loads(r) for r in a.records.read_text().splitlines()])
                     if a.records else sensor_jobs(),indent=2))
