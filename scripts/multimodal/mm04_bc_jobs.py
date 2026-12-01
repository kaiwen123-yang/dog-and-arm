"""B/C work shared by the MM04 resource coordinator and its offline collection seals."""
import argparse
import json
from pathlib import Path
from statistics import median

REPAIR_INDICES=(0,1,6,8,9,14,15,16,17,22,23,24,25,30,32,33)
SEEDS=(1701,1702,1703)


def read(p):
    return json.loads(p.read_text())


def bc_jobs(root,make):
    refs=[]
    for i in REPAIR_INDICES:
        path=root/f"B/reference-v2.1/{i:02d}/result.json"
        yield make(f"B-repair-{i:02d}","mm04_b_native",["--index",i,"--split","train","--repair"],
            path,[root/"inputs/plant.ready", root/"B/reference/train"/f"{i:02d}"/"result.json"],1,reference_episodes=1)
        refs.append(path)
    yield make("B-seal-repaired-members","mm04_bc_jobs",["seal"],root/"inputs/b-common-ready.json",refs)
    yield make("B-reference-attained-motion","mm04_bc_jobs",["audit"],root/"B/reference-motion.json",
        [*refs,*[root/f"B/reference/{split}/{i:02d}/result.json" for split in ("train","dev") for i in range(40)]])
    for seed in SEEDS:
        low=root/f"B/warm/seed{seed}/full.pt"
        for variant in ("window","belief","oracle"):
            folder=root/f"C/{variant}/seed{seed}"
            receipts=[]
            for i in range(8):
                p=folder/f"development/{i:02d}/result.json"
                yield make(f"C-development-{variant}-{seed}-{i}","mm04_c_eval",
                    ["--seed",seed,"--variant",variant,"--index",i,"--low",low],
                    p,[folder/"result.json",low.with_name("result.json")],1,evaluation_episodes=1)
                receipts.append(p)
            yield make(f"C-freeze-{variant}-{seed}","mm04_bc_jobs",["freeze","--seed",seed,"--variant",variant],
                       folder/"development.json",receipts)
    # Each screen and reload is a single lease in the common 576-case pool.
    # The coordinator must enforce that same ceiling against all packages.
    for method in ("L-BC","L-PPO"):
        for block in range(1,5):
            folder=root/"B/review"/method/f"block{block}"
            training=[root/"B"/method/f"seed{s}"/f"block{block}/result.json" for s in SEEDS]
            legacy=[root/f"B/legacy/seed{s}/{i:02d}/result.json" for s in SEEDS for i in range(40)]
            prev=[folder.parent/f"block{block-1}/decision.json"] if block>1 else []
            args=["--method",method,"--block",block]
            yield make(f"B-screen-{method}-{block}","mm04_b_gate",["screen",*args],folder/"screen.json",[*training,*legacy,*prev])
            if not (folder/"screen.json").is_file(): continue
            seeds=read(folder/"screen.json")["confirm_seeds"]
            charge=40*len(seeds)
            group=f"B-confirm-{method}-{block}"
            if seeds:
                yield make(group,"mm04_b_gate",["reload",*args],folder/"reloaded.json",[folder/"screen.json"],
                           1,confirmation_episodes=charge)
                gates=[folder/"reloaded.json"]
            else:
                gates=[]
            yield make(f"B-decision-{method}-{block}","mm04_b_gate",["decide",*args],folder/"decision.json",
                       [folder/"screen.json",*gates])


def main():
    from scripts.multimodal.mm03_launch import write
    ap=argparse.ArgumentParser()
    ap.add_argument("action",choices=["seal","freeze","audit"])
    ap.add_argument("--root",required=True,type=Path)
    ap.add_argument("--seed",type=int)
    ap.add_argument("--variant")
    args=ap.parse_args()
    if args.action=="audit":
        from scripts.multimodal.mm04_b_gate import motion_measurement
        by_version={}
        for version,paths in (("v2.0-train",sorted((args.root/"B/reference/train").glob("*/result.json"))),
                              ("v2.0-dev",sorted((args.root/"B/reference/dev").glob("*/result.json"))),
                              ("v2.1-train",sorted((args.root/"B/reference-v2.1").glob("*/result.json")))):
            records=[]
            for p in paths:
                row=read(p)
                check=motion_measurement(p.parent,row)
                records.append(dict(case=p.parent.name,group=row["group"],physics_steps=row["physics_steps"],
                    failure=row["failure"],raw_passed=row["passed"],motion=check,passed=row["passed"] and check["passed"]))
            by_version[version]=dict(passed=sum(r["passed"] for r in records),total=len(records),cases=records)
        write(args.root/"B/reference-motion.json",by_version)
    elif args.action=="seal":
        rows=[read(args.root/f"B/reference-v2.1/{i:02d}/result.json") for i in REPAIR_INDICES]
        if not all(x["split"]=="train" and x["reference_version"]=="v2.1" for x in rows):
            raise ValueError("Invalid shared repaired training set")
        write(args.root/"inputs/b-common-ready.json",dict(version="v2.1",indices=REPAIR_INDICES,
            reference_paid_control=sum(x["active"]+x["prefix"] for x in rows),passed=sum(x["passed"] for x in rows),
            shared_warm_source="v2.0 40 training reference episodes; inherited paid 8000 updates",
            change="v2.1 bounded feedforward stance trim; damped wheel-only gyro feedback; 1024 matched BC/block"))
    else:
        folder=args.root/f"C/{args.variant}/seed{args.seed}"
        rows=[read(folder/f"development/{i:02d}/result.json") for i in range(8)]
        if len({(r["scene"],r["side"],r["goal"]) for r in rows})!=8: raise ValueError("Unmatched development cohort")
        write(folder/"development.json",dict(method=args.variant,seed=args.seed,episodes=8,rows=rows,
            full=str(folder/"full.pt"),low=rows[0]["low"],successes=sum(r["success"] for r in rows),
            median_ordered_events=median(r["ordered_event_count"] for r in rows),
            deployable=args.variant!="oracle",common_parent=args.variant=="belief"))


if __name__=="__main__": main()

