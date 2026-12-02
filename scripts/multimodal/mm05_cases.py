"""Resident native process pool and fixed-protocol public packages."""
from collections import Counter
from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from scripts.multimodal.mm03_c_native import send,receive
from scripts.multimodal.mm04_de import instruction
from scripts.multimodal.mm05_common import *
from scripts.multimodal.mm05_policy import Group


class Pool:
    def __init__(self,count):
        self.procs=[subprocess.Popen([str(REPO/".venv/bin/python"),"-u","-m","scripts.multimodal.mm05_native"],
            cwd=REPO,stdin=subprocess.PIPE,stdout=subprocess.PIPE) for _ in range(count)]

    def submit(self,messages):
        for k,msg in messages.items():send(self.procs[k].stdin,msg)

    def receive(self,keys):
        return {k:receive(self.procs[k].stdout) for k in keys}

    def rpc(self,messages):
        self.submit(messages);return self.receive(messages)

    def close(self):
        for p in self.procs:
            if p.poll() is None:
                try: send(p.stdin,None)
                except BrokenPipeError: pass
        for p in self.procs:p.stdin.close();p.stdout.close();p.wait()

    def __enter__(self):return self
    def __exit__(self,*exc):self.close()


def package(path):
    from scripts.multimodal.mm04_de_learning import Residual
    p=read(path) if str(path).endswith(".json") else torch.load(path,map_location="cpu",weights_only=False)
    actor=None
    if "actor_weights" in p:
        actor=Residual(260 if p["identity"]["high_kind"]=="H9" else 96).cuda().eval()
        actor.load_state_dict(p["actor_weights"])
    adapter=None
    if p.get("adapter"):
        from scripts.multimodal.mm05_memory import load_adapter
        adapter=load_adapter(p["adapter"])
    return Group(p["identity"],actor,adapter),p


def on_success(row,folder,policy):
    if not row["success"] or row["origin"]!="frame0" or row["teacher_steps"] or row["source_policy"].startswith(("oracle","C-oracle","teacher")):return
    import shutil
    base=ROOT/"F/success"
    base.mkdir(parents=True,exist_ok=True)
    with (base/"first.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not (base/"first.json").exists():
            frozen=base/("first"+Path(policy).suffix)
            shutil.copy2(policy,frozen)
            write(base/"first.json",dict(case=str(folder/"result.json"),episode=str(folder/"episode"),checkpoint=str(frozen),
                sha256=digest(frozen),behavior_history=str(folder/"behavior.json") if (folder/"behavior.json").exists() else None,role=row["role"],method=row["source_policy"],scene=row["scene"],side=row["side"],goal=row["goal"]))
    if row["role"] in ("dev","public","reload","formal") and row["source_policy"].startswith(("M05-","C-memory","C-base")):
        rec=base/"first-new-public.json"
        with (base/"public.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            if not rec.exists():
                frozen=base/("public"+Path(policy).suffix)
                shutil.copy2(policy,frozen)
                write(rec,dict(case=str(folder/"result.json"),episode=str(folder/"episode"),checkpoint=str(frozen),
                      sha256=digest(frozen),scene=row["scene"],side=row["side"],goal=row["goal"],method=row["source_policy"]))


def evaluate(policy,folder,conditions,role,method,width=4,keep=0):
    folder=Path(folder)
    todo=[(i,tuple(s)) for i,s in enumerate(conditions) if not (folder/f"{i:03d}/result.json").is_file()]
    if todo:
        group,_=package(policy)
        with Pool(min(width,len(todo))) as pool:
            waiting=iter(todo)
            actives={}
            obs={}
            def fill(keys):
                jobs={}
                for k in keys:
                    pair=next(waiting,None)
                    if pair is None:continue
                    i,(scene,side,goal)=pair
                    job=dict(scene=scene,side=side,goal=goal,role=role,method=method,id=f"{folder.name}-{i:03d}",
                        checkpoint=str(policy),sha=digest(policy),oracle=method=="C-oracle")
                    jobs[k]=("reset",job);actives[k]=(i,job)
                obs.update(pool.rpc(jobs))
                group.reset({k:instruction(j["side"],j["goal"]) for k,(_,j) in jobs.items()})
            fill(range(len(pool.procs)))
            while obs:
                preds=group.observe(obs)
                new=pool.rpc({k:("step",p["action"]) for k,p in preds.items()})
                done=[k for k,o in new.items() if o["done"]]
                for k in done:
                    i,j=actives.pop(k)
                    dest=folder/f"{i:03d}"
                    row=pool.rpc({k:("finish",str(dest),keep=="all" or i==keep,False)})[k]
                    on_success(row,dest,policy)
                    del new[k]
                obs=new
                fill(done)
    rows=[read(folder/f"{i:03d}/result.json") for i in range(len(conditions))]
    stat=score(rows)
    write(folder/"cases.json",dict(policy=str(policy),sha=digest(policy),role=role,method=method,
          conditions=conditions,cases=[str(folder/f"{i:03d}/result.json") for i in range(len(rows))],**stat))
    return rows


def score(rows):
    failures=Counter((r["first_failure"] or {}).get("reason","success") for r in rows)
    distances=[r["closest_station_m"] for r in rows]
    return dict(denominator=len(rows),success=sum(r["success"] for r in rows),
        ordered_events=sum(r["ordered_event_count"] for r in rows),settled=sum(r["ordered_event_count"]>=2 for r in rows),
        support_collision=sum(v for k,v in failures.items() if any(t in k for t in ("support","contact","collision"))),
        p95_station_m=float(np.quantile(distances,.95)),failures=dict(failures),
        physics_substeps=sum(r["paid_substeps"] for r in rows),
        event_reach_counts=[sum(r["ordered_event_count"]>=i for r in rows) for i in range(1,13)],
        failure_phases=dict(Counter((r["first_failure"] or {}).get("phase","success") for r in rows)),
        max_continuous_settle_s=max((r.get("peak_continuous_settle_s",0.) for r in rows),default=0.))


def rank(s):
    return (s["success"],s["ordered_events"],s["settled"],-s["support_collision"],-s["p95_station_m"])


def conditions(scenes):
    return [(scene,side,goal) for scene in scenes for side,goal in TASKS]


def a0():
    base=ROOT/"A/cross"
    def seed_matrix(seed):
        highs,lows=candidates(seed)
        for high,h in highs.items():
            for low,l in lows.items():
                dest=base/f"{high}-{low}"/str(seed)
                policy=dest/"package.json"
                write(policy,dict(identity=identity(h,l,high),method=high+"-"+low))
                evaluate(policy,dest,conditions(["tr_nominal"]),"parent","A-"+high+"-"+low,4,0)
    with ThreadPoolExecutor(3) as ex:list(ex.map(seed_matrix,SEEDS))
    ranks={}
    for fam in sorted(base.iterdir()):
        rs=[read(p) for p in sorted(fam.glob("*/[0-9][0-9][0-9]/result.json"))]
        if len(rs)!=12:raise ValueError(("incomplete common family",fam,len(rs)))
        ranks[fam.name]=score(rs)
    name=max(ranks,key=lambda k:rank(ranks[k]))
    chosen={}
    for seed in SEEDS:
        p=base/name/str(seed)/"package.json"
        # New Group, reloaded torch modules and a fresh independent native process.
        rows=evaluate(p,ROOT/f"A/reload/{seed}",conditions(["tr_nominal"])[:1],"parent-reload","A-"+name,1)
        original=read(p.parent/"000/result.json")
        if any(rows[0][k]!=original[k] for k in ("events","physics_steps","success","first_failure")):
            raise RuntimeError(f"Fixed-protocol parent reload mismatch at {seed}")
        chosen[str(seed)]=read(p)["identity"]
    write(ROOT/"A/A0-initial-parent.json",dict(family=name,candidates=ranks,selected=chosen,independent_reloads=3,
        terminal_check=read(ROOT/"A/terminal-check.json"),protocol=PROTOCOL))


if __name__=="__main__":a0()
