"""Native MM06 evaluation. The 500 Hz reference judge owns every event and terminal."""
import argparse
from collections import Counter
from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import shutil
import subprocess
import sys
import numpy as np

from scripts.multimodal.mm05_common import DEV, PUBLIC, SEEDS, TASKS, REPO, digest, read, signature, write

ROOT = Path("/root/autodl-tmp/mm06-20261203")
REG = REPO / "results/planning/multimodal_mm06_20261203/registration.json"
METHODS = ("M06-BC", "M06-RL", "M06-CUR")
EVAL = ROOT / "F/eval"


@contextmanager
def lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield


def location(role, method, seed, block):
    return EVAL / role / method / str(seed) / f"block{block}"


def conditions(scenes):
    return [(scene, side, goal) for scene in scenes for side, goal in TASKS]


def summarize(rows, block):
    by_task = Counter()
    for r in rows:
        by_task[r["side"], int(r["goal"])] += r["ordered_event_count"]
    n = [r["ordered_event_count"] for r in rows]
    support = [bool(r.get("first_failure")) and not r["first_failure"]["reason"].startswith("timeout:") for r in rows]
    valid_angles = [min(r["goal"], max(0., r["constraint_valid_grip_open_deg"])) for r in rows]
    rank = [sum(r["success"] for r in rows), min(by_task[t] for t in TASKS), sum(n),
            sum(i >= 2 for i in n), sum(i >= 4 for i in n),
            sum(min(r["peak_continuous_settle_s"], 1.) for r in rows), sum(valid_angles), -sum(support), -block]
    return dict(selection_tuple=rank, denominator=len(rows), success=rank[0], ordered_events=rank[2],
                settled=rank[3], grasp=rank[4], physics_substeps=sum(r["paid_substeps"] for r in rows),
                event_reach_counts=[sum(i >= stage for i in n) for stage in range(1,13)],
                failure_reasons=dict(Counter((r["first_failure"] or {}).get("reason","success") for r in rows)))


def first(row, dest, policy, method, seed):
    if not row["success"] or row["origin"]!="frame0" or row["teacher_steps"] or row["ordered_event_count"]!=12:
        return
    if not (dest/"episode/metadata.json").is_file():
        raise ValueError("Qualifying first success requires the original episode")
    base=ROOT/"F/first-success"
    with lock(base/"first.lock"):
        if (base/"source.json").exists():
            return
        frozen=base/"deploy.pt"
        shutil.copy2(policy,frozen)
        if digest(frozen)!=digest(policy):
            raise ValueError("First-success package changed while freezing")
        source=Path(policy)
        training=source.parents[2]/"full.pt" if source.name=="behavior.pt" else source.parent/"full.pt"
        if not training.exists() and (source.parent/"training.pt").exists():training=source.parent/"training.pt"
        companion=None
        if training.exists():
            # The running learner replaces full.pt atomically. Pin the exact pre-update inode while its
            # rollout is in flight, with original replay intervals and optimizer/RNG/current queues.
            target=base/"learner-at-behavior.pt"
            if not target.exists():os.link(training,target)
            companion=dict(path=str(target),source=str(training),sha256=digest(target))
        write(base/"source.json",dict(checkpoint=str(frozen),full_learner=companion,source_checkpoint=str(policy),sha256=digest(frozen),
              scene=row["scene"],side=row["side"],goal=row["goal"],method=method,seed=seed,role=row["role"],
              behavior_history=str(dest/"behavior.json") if (dest/"behavior.json").exists() else None,
              case=str(dest/"result.json"),episode=str(dest/"episode")))


def evaluate(policy, dest, conds, role, method, seed, block, width=None):
    from scripts.multimodal.mm04_de import instruction
    from scripts.multimodal.mm06_native import Pool
    policy=Path(policy).resolve()
    sha=digest(policy)
    ident=dict(policy=str(policy),sha256=sha,conditions=[list(x) for x in conds],role=role,method=method,seed=seed,block=block)
    with lock(dest/"suite.lock"):
        manifest=dest/"manifest.json"
        if manifest.exists() and read(manifest)!=ident:
            raise ValueError(f"Case membership or policy drift at {dest}")
        write(manifest,ident)
        todo=[]
        for i,cond in enumerate(conds):
            d=dest/f"{i:03d}"
            if (d/"result.json").is_file():
                r=read(d/"result.json")
                if r["sha"]!=sha or (r["scene"],r["side"],r["goal"])!=tuple(cond):
                    raise ValueError("Saved native case identity changed")
                first(r,d,policy,method,seed)
            elif (d/"started.json").exists():
                raise RuntimeError(f"Unreconciled native attempt: {d}; preserve its paid/unknown work")
            else:
                todo.append((i,cond))
        if todo:
            from scripts.multimodal.mm06_policy import Group06
            if method=="H06-common":
                group=Group06(policy)
                def actions(features):
                    return features
            else:
                from scripts.multimodal.mm06_main import package,act
                group,actor,_=package(policy)
                def actions(features):
                    return act(group,features,list(features),actor)
            width=min(width or int(os.environ.get("MM06_AUX_WIDTH","1")),len(todo))
            with Pool(width) as pool:
                jobs=iter(todo)
                active={}
                commands={}
                def fill(keys):
                    reset={}
                    for k in keys:
                        item=next(jobs,None)
                        if item is None:
                            continue
                        i,(scene,side,goal)=item
                        job=dict(id=f"{role}-{method}-{seed}-{block}-{i}",method=method,role=role,scene=scene,side=side,
                                 goal=goal,origin="frame0",checkpoint=str(policy),sha=sha)
                        write(dest/f"{i:03d}/started.json",job)
                        active[k]=(i,job)
                        commands[k]=[]
                        reset[k]=("reset",job)
                    group.reset({k:instruction(job["side"],job["goal"]) for k,(_,job) in reset.items()})
                    return pool.rpc(reset) if reset else {}
                obs=fill(range(width))
                while obs:
                    if role=="dev" and method=="M06-CUR" and block<=3:
                        for k,o in obs.items():
                            i,job=active[k]
                            phase=int(o["phase"])
                            if job["scene"]!="tr_nominal" or phase<1:continue
                            cap=dest/f"{i:03d}/prefixes"/f"phase{phase}.pkl.zst"
                            receipt=cap.with_suffix(".json")
                            if receipt.exists():continue
                            pool.rpc({k:("capture",str(cap))})
                            g=(0,0,1,1,2,2,3,3,3,4,5,5)[phase]
                            write(receipt,dict(path=str(cap),tick=int(o["tick"]),actual_phase=phase,phase_group=g,
                                source="frozen_student_prefix",raw_snapshot_prefix=True,parent_sha256=sha,
                                scene=job["scene"],side=job["side"],goal=job["goal"]))
                    pred=actions(group.observe(obs))
                    for k,f in pred.items():
                        o=obs[k]
                        commands[k].append((o["steps"],f["proposal"],f["act"],f["action"],f["executor"],
                                            f["constraint_relaxation"],f["conflict"]))
                    obs=pool.rpc({k:("step",x["action"]) for k,x in pred.items()})
                    done=[k for k,o in obs.items() if o["done"]]
                    for k in done:
                        i,job=active.pop(k)
                        folder=dest/f"{i:03d}"
                        history=commands.pop(k)
                        names=("start_step","proposal","applied_high","action23","feasible_interval",
                               "constraint_relaxation","projection_conflict")
                        audit=folder/"execution.npz"
                        with audit.with_suffix(".part").open("wb") as f:
                            np.savez_compressed(f,**{name:np.asarray(col) for name,col in zip(names,zip(*history))})
                        audit.with_suffix(".part").replace(audit)
                        row=pool.rpc({k:("finish",str(folder),True,False)})[k]
                        if row["teacher_steps"] or row["origin"]!="frame0" or not row["terminated"]:
                            raise ValueError("Native evaluation identity or terminal drift")
                        first(row,folder,policy,method,seed)
                        obs.pop(k)
                    obs.update(fill(done))
        saved=[str(dest/f"{i:03d}/result.json") for i in range(len(conds))]
        out=ident|summarize([read(p) for p in saved],block)|dict(cases=saved)
        if role=="dev" and method=="M06-CUR" and block<=3:
            bank=ROOT/f"D/main/{method}/{seed}/block{block}/student-prefixes.json"
            write(bank,dict(policy_sha256=sha,points=[read(p) for p in sorted(dest.glob("*/prefixes/*.json"))]))
        write(dest/"cases.json",out)
        return out


def reserve(tag,n,first_seven=False,world=False):
    base=ROOT/"F"/("wm-confirmations" if world else "confirmations")
    with lock(base/"budget.lock"):
        file=base/(signature(tag)+".json")
        row=dict(key=tag,episodes=n)
        if file.exists():
            if read(file)!=row:raise ValueError("Confirmation reservation drift")
            return True
        total=sum(read(p)["episodes"] for p in base.glob("*.json"))
        cap=12 if world else 36 if first_seven or (ROOT/"F/first-success/checks.json").exists() else 29
        if total+n>cap:return False
        write(file,row)
        return True


def first_checks():
    f=ROOT/"F/first-success"
    if not (f/"source.json").exists():return
    with lock(f/"checks.lock"):
        record=read(f/"source.json")
        video(f/"first-frame0-1080p25.mp4",record["case"],"First pure frame0 success",record["role"])
        if (f/"checks.json").exists():return
        if not reserve("first-pure-frame0",7,first_seven=True):raise RuntimeError("Reserved first-success budget unavailable")
        cond=tuple(record[k] for k in ("scene","side","goal"))
        def run(cases,folder):
            # A new group, isolated native worker and separate immutable trajectory for each reload.
            return evaluate(record["checkpoint"],f/folder,cases,"reload",record["method"],record["seed"],0,width=1)
        reloads=[run([cond],f"reload{i}") for i in range(3)]
        four=run(conditions([record["scene"]]),"four-tasks")
        write(f/"checks.json",dict(source=record,reloads=reloads,reload_successes=sum(s["success"] for s in reloads),four_tasks=four))


def video(path,case,name,role):
    from scripts.multimodal.mm03_videos import render
    path.parent.mkdir(exist_ok=True,parents=True)
    case=Path(case)
    rec=render(case,case.parent/"episode",path,name,False)
    rec.update(role=role,file=str(path),sha256=digest(path),selection=name)
    write(path.with_suffix(".json"),rec)
    return rec


def teacher_video():
    candidates=[]
    for path in sorted((ROOT/"D/teacher").glob("*/result.json")):
        row=read(path)
        if row["role"]=="teacher" and row["origin"]=="frame0" and row["terminated"]:
            candidates.append((path,row))
    if not candidates:raise ValueError("No complete MM06 collection case is available")
    top=max(r["ordered_event_count"] for _,r in candidates)
    eligible=sorted([(r["physics_steps"],str(p),p) for p,r in candidates if r["ordered_event_count"]==top])
    p=eligible[(len(eligible)-1)//2][2]
    out=ROOT/"F/videos/teacher-collection.mp4"
    rec=video(out,p,"MM06 teacher collection","teacher collection")
    rec.update(selection="Median duration among the highest ordered-event group of the 48 initial new teacher attempts (lower median, path tie-break)",
           registered_cases=len(candidates),group_size=len(eligible),formal_evaluation=False,new_pure_student_success=False)
    write(out.with_suffix(".json"),rec)


def common_video():
    suites=[read(location("common","H06-common",s,1)/"cases.json") for s in SEEDS]
    candidates=[p for suite in suites for p in suite["cases"]]
    chosen=max(candidates,key=lambda p:(read(p)["ordered_event_count"],read(p)["peak_continuous_settle_s"],
                                      read(p)["constraint_valid_grip_open_deg"],-candidates.index(p)))
    out=ROOT/"F/videos/common-bc-half1-dev.mp4"
    rec=video(out,chosen,"H06 common BC 4096 updates","common-parent development")
    rec.update(selection="Deepest ordered prefix in the first 4 frozen nominal tasks per seed; ties use legal settle, constraint-valid angle, then registered order.",
               evaluated_cases=len(candidates),formal_evaluation=False,student_all_23=True)
    write(out.with_suffix(".json"),rec)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role",choices=["common","dev","iql","first","decision","final","history","teacher-video","common-video"])
    parser.add_argument("--seed",type=int,choices=SEEDS)
    parser.add_argument("--block",type=int,default=1)
    parser.add_argument("--method")
    parser.add_argument("--policy",type=Path)
    args=parser.parse_args()
    if args.role=="teacher-video":return teacher_video()
    if args.role=="common-video":return common_video()
    if args.role=="first":return first_checks()
    if args.role in ("decision","final","history"):
        from scripts.multimodal.mm06_eval_selection import decision,final,history
        return {"decision":decision,"final":final,"history":history}[args.role]()
    method=args.method or {"common":"H06-common","iql":"M06-IQL"}.get(args.role)
    if not method or not args.policy or not args.seed:parser.error("method, policy and seed are required")
    rows=conditions(["tr_nominal"] if args.role=="common" else DEV)
    evaluate(args.policy,location(args.role,method,args.seed,args.block),rows,args.role,method,args.seed,args.block)


if __name__=="__main__":main()
