"""D007 design only. No SSH, workers, training, or sample identities.
python design.py --csv > planned.csv; python design.py --check
"""
import csv
from collections import Counter
from itertools import product
import json
import sys

LOADS = ("lo", "mid", "hi")
TASKS = ("pull15", "pull25", "push15", "push25")
DOMAINS = ("reference", "shift")
A = tuple(f"w{w}_t{t}_c{c}" for w,t,c in product((51,71),(0,1),(5,6)))
B = ("current12", "early_read_late", "early_read_now", "early_read_zero",
     "timed_placebo", "analytic_early")
C = ("D6", "tangent", "radial", "both", "fixed_equal", "both_no_wheel")
D = ("D5", "D6", "wait_control", "linear_stop", "predict_stop", "predict_arm")
E = ("K", "D5", "D6", "hybrid_admittance", "candidate", "matched_clock", "arm_only", "no_wheel")
F = ("same", "t_plus", "t_minus", "r_plus", "r_minus", "pace_plus", "pace_minus")
REQUIRED = {"A": "identity", "B": "early_signal", "C": "axis_check", "D": "unload_check",
            "E": "freeze_candidates", "F": "exact_snapshot"}

def row(lane, root, task, load, method, domain="reference", fork="", parent=""):
    code = ".".join([lane,root,task,load,domain,str(fork) or "full",method])
    return dict(plan_id=code,lane=lane,root_slot=root,command=task,load=load,domain=domain,
                method=method,fork_tick=fork,parent=parent,gate=REQUIRED[lane],
                status="DESIGN_ONLY",mode="suffix" if parent else "full")

def make():
    for lane,methods in (("A",A),("B",B),("C",C),("D",D)):
        for i in range(16 if lane=="D" else 12):
            slot=f"{lane}{i:02}"
            task="pull15" if lane=="D" and i%2==0 else "pull25"
            for load,method in product(LOADS,methods):
                yield row(lane,slot,task,load,method)
    for task,i,load,domain,method in product(TASKS,range(8),LOADS,DOMAINS,E):
        yield row("E",f"E{TASKS.index(task)*8+i:02}",task,load,method,domain)
    for i,load,tick,method in product(range(8),LOADS,(-5,90,190),F):
        slot=f"A{i:02}"
        parent=row("A",slot,"pull25",load,"w71_t1_c6")["plan_id"]
        yield row("F",slot,"pull25",load,method,fork=tick,parent=parent)

def check(rows):
    ids={r["plan_id"] for r in rows}
    assert len(ids)==len(rows)==3048
    counts=Counter(r["lane"] for r in rows)
    assert counts==dict(A=288,B=216,C=216,D=288,E=1536,F=504)
    assert all(r["status"]=="DESIGN_ONLY" for r in rows)
    assert all(r["parent"] in ids for r in rows if r["mode"]=="suffix")
    slots={k:{r["root_slot"] for r in rows if r["lane"]==k} for k in counts}
    assert slots["F"]<=slots["A"] and len(set.union(*slots.values()))==84
    assert not slots["E"] & set.union(*(slots[k] for k in "ABCDF"))
    for lane,methods in zip("ABCDE",(A,B,C,D,E)):
        blocks=Counter((r["root_slot"],r["command"],r["load"],r["domain"]) for r in rows if r["lane"]==lane)
        assert set(blocks.values())=={len(methods)}
    return dict(state="DESIGN_ONLY",full_starts=2544,optional_suffixes=504,slots=84,
                per_lane=counts,physical_jobs_issued=0,blind_roots=0)

if __name__=="__main__":
    plan=list(make())
    report=check(plan)
    if sys.argv[1:]==["--csv"]:
        w=csv.DictWriter(sys.stdout,fieldnames=plan[0].keys(),lineterminator="\n")
        w.writeheader()
        w.writerows(plan)
    else:
        print(json.dumps(report,indent=2))

