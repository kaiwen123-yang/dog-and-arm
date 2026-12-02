"""Rotate same-seed methods in 8192-decision cohorts. Preserve CUR block two for late forks."""
import fcntl
from pathlib import Path
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from scripts.multimodal.mm05_common import *
from scripts.multimodal.mm05_cases import Pool,evaluate,conditions,score
from scripts.multimodal.mm05_chain import Chain

METHODS=("M05-BC","M05-RL","M05-CUR")


def destination(stage,m,s,b):return ROOT/f"D/{stage}/{m}/{s}/block{b}"


def reservation(key,n,first=False):
    dst=ROOT/"F/confirmations";dst.mkdir(parents=True,exist_ok=True)
    with (dst/"pool.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        p=dst/(key+".json")
        if p.exists():return True
        records=[read(x) for x in dst.glob("*.json")]
        if sum(x["n"] for x in records)+n>36 or (not first and sum(x["n"] for x in records if not x["first"])+n>22):return False
        write(p,dict(n=n,first=first));return True


def review(method,block):
    a1=read(ROOT/"A/A1-main-low.json");seeds={};qualified=[]
    for seed in SEEDS:
        current=destination("main",method,seed,block)
        prev=Path(a1["source_folders"][str(seed)] if block==1 else
            read(ROOT/f"D/review/{method}/block{block-1}.json")["seeds"][str(seed)]["best_nominal"])
        before=[read(prev/f"{i:03d}/result.json") for i in range(4)]
        after=[read(current/f"development/{i:03d}/result.json") for i in range(4)]
        a,b=score(before),score(after)
        eligible=b["success"]>=a["success"] and b["ordered_events"]>=a["ordered_events"] and (
            (b["success"],b["ordered_events"])>(a["success"],a["ordered_events"]) or
            b["p95_station_m"]<=.8*a["p95_station_m"] or (a["support_collision"]-b["support_collision"])/4>=.10)
        confirmed=False
        if eligible and reservation(f"{method}-{seed}-b{block}",1):
            idx=max(range(4),key=lambda i:(after[i]["ordered_event_count"]-before[i]["ordered_event_count"],
                   before[i]["closest_station_m"]-after[i]["closest_station_m"]))
            r=evaluate(current/"deploy.pt",current/"confirm",[conditions(["tr_nominal"])[idx]],"reload",method,1)[0]
            confirmed=all(after[idx][k]==r[k] for k in ("events","first_failure","physics_steps"))
        if confirmed:qualified.append(seed)
        seeds[str(seed)]=dict(before=a,after=b,confirmed=confirmed,best_nominal=str(current/"development" if confirmed else prev))
    write(ROOT/f"D/review/{method}/block{block}.json",dict(qualified=qualified,seeds=seeds,confirmed_improvement=len(qualified)>=2))


def freeze_cur_parent(seed):
    """Seal the paid block-two parent independently of BC/RL evaluation and recipe review."""
    from scripts.multimodal.mm05_data import torch_load
    folder=destination("main","M05-CUR",seed,2);src=folder/"full.pt"
    dest=ROOT/"D/frozen-CUR-block2";dest.mkdir(parents=True,exist_ok=True)
    with (dest/"parent.lock").open("a") as guard:
        fcntl.flock(guard,fcntl.LOCK_EX)
        rec=dest/f"{seed}.json"
        if not rec.exists():
            cp=torch_load(src);paid=cp["paid"]
            if (cp["chunk"]*256!=524288 or paid["students"]!=524288 or paid["frame0"]!=262144 or
                    paid["restored"]!=262144 or tuple(cp["credit"])!=(0,0) or cp["unconsumed_queue_ids"]):
                raise ValueError("Incomplete paid CUR parent")
            immutable=dest/f"{seed}.pt"
            if not immutable.exists():
                import os
                os.link(src,immutable)
            if digest(immutable)!=digest(src):raise ValueError("CUR parent changed at the freeze boundary")
            write(rec,dict(checkpoint=str(immutable),sha256=digest(immutable),source=str(src),paid=paid,
                           consumption_ack=cp["consumption_ack_through"]))
        records=[dest/f"{seed_id}.json" for seed_id in SEEDS]
        if all(x.exists() for x in records) and not (ROOT/"D/CUR-block2.json").exists():
            write(ROOT/"D/CUR-block2.json",dict(parents={str(s):read(x) for s,x in zip(SEEDS,records,strict=True)},
                  late_forks=True,freeze="all three paid CUR parents; development evaluation proceeds independently"))


def seal_block2_labels(seed):
    folder=destination("main","M05-BC",seed,2)
    dest=ROOT/"D/frozen-BC-members";dest.mkdir(parents=True,exist_ok=True)
    with (dest/"membership.lock").open("a") as guard:
        fcntl.flock(guard,fcntl.LOCK_EX)
        record=dest/f"{seed}.json"
        if not record.exists():
            progress=read(folder/"progress.json")
            if progress["paid"]["students"]!=524288 or progress["chunk"]!=2048:raise ValueError("Incomplete common BC member set")
            labels=sorted(folder.glob("rollouts/*/common_labels.npz"))
            if not labels:raise ValueError("Missing all student correction labels")
            write(record,dict(seed=seed,source=str(folder),members=list(map(str,labels)),
                 membership_sha=signature(list(map(str,labels))),paid_students=524288))
        if not (ROOT/"D/BC-block2-members.json").exists() and all((dest/f"{s}.json").exists() for s in SEEDS):
            write(ROOT/"D/BC-block2-members.json",dict(seeds={str(s):str(dest/f"{s}.json") for s in SEEDS}))


def worker(stage,method,block,quota_width,paired_control=False):
    chains={};pool=None
    try:
        for slice_num in range((262144 if stage=="starter" else 524288)//8192):
            for seed in SEEDS:
                d=destination(stage,method,seed,block)
                if (d/"result.json").exists():continue
                if seed not in chains:
                    parent=None
                    if block>1:
                        if block==3 and method not in METHODS:parent=Path(read(ROOT/"D/CUR-block2.json")["parents"][str(seed)]["checkpoint"])
                        else:parent=destination(stage if method not in METHODS else "main",method,seed,block-1)/"full.pt"
                    chains[seed]=Chain(stage,method,seed,block,parent)
                chain=chains[seed];width=quota_width
                from scripts.multimodal.mm05_allocation import width as cohort_width
                width=cohort_width(stage,block,seed,slice_num,width)
                if chain.sampler_pack:width=max(width,chain.sampler_pack.get("width",width))
                if pool is None or width!=len(pool.procs):
                    if pool:pool.close()
                    pool=Pool(width)
                remaining=(slice_num+1)*8192-chain.totals["students"]
                if remaining>0:chain.advance(pool,remaining)
                if stage=="main" and block==2 and chain.totals["students"]==chain.target:
                    if method=="M05-CUR":freeze_cur_parent(seed)
                    if method=="M05-BC":seal_block2_labels(seed)
                write(d/f"rotation/{slice_num:03d}.json",dict(paid=chain.totals,seed=seed,workers=width))
                if stage=="main" and not paired_control:
                    methods=read(ROOT/f"D/cohort-block{block}.json")["methods"]
                    while not all((destination(stage,m,seed,block)/f"rotation/{slice_num:03d}.json").exists() or
                                  (destination(stage,m,seed,block)/"result.json").exists() for m in methods):
                        if any((ROOT/f"D/cohort-faults/{m}-{block}.json").exists() for m in methods):raise RuntimeError("Comparison peer failed")
                        time.sleep(1)
        if pool:pool.close();pool=None
        for chain in chains.values():chain.finish()
    finally:
        if pool:pool.close()


def run_group(stage,methods,block,width,paired_control=False):
    if stage=="main" and not paired_control:write(ROOT/f"D/cohort-block{block}.json",dict(methods=methods))
    def launch(m):
        args=[sys.executable,"-u","-m","scripts.multimodal.mm05_task","worker",stage,m,str(block),str(width)]+(["paired-control"] if paired_control else [])
        with (ROOT/f"logs/D-{stage}-{m}-b{block}.log").open("a") as f:rc=subprocess.run(args,stdout=f,stderr=subprocess.STDOUT).returncode
        if rc:
            write(ROOT/f"D/cohort-faults/{m}-{block}.json",dict(returncode=rc,argv=args))
            raise RuntimeError(f"{m} block {block} exited {rc}")
    with ThreadPoolExecutor(len(methods)) as ex:list(ex.map(launch,methods))


def run(which):
    if which=="starter":
        run_group("starter",["M05-starter"],1,3)
        write(ROOT/"D/starter/complete.json",dict(chains=[str(destination("starter","M05-starter",s,1)/"result.json") for s in SEEDS],
              merge=False,reason="Separate pilot optimizer and BC membership. Main starts from the registered common parent."))
    elif which=="main":
        active=list(METHODS)
        for block in (1,2,3,4):
            if not active:break
            run_group("main",active,block,3)
            if block==2:
                for seed in SEEDS:freeze_cur_parent(seed);seal_block2_labels(seed)
            for m in active:review(m,block)
            if block>=2:
                continuing=[m for m in active if block<4 and any(read(ROOT/f"D/review/{m}/block{b}.json")["confirmed_improvement"] for b in (block-1,block))]
                for m in set(active)-set(continuing):
                    write(ROOT/f"D/review/{m}/natural-stop.json",dict(last_block=block,method=m,
                        reason="registered maximum" if block==4 else "no confirmed progress across two blocks"))
                active=continuing
        write(ROOT/"D/main/complete.json",dict(methods=list(METHODS),blocks={m:len(list((ROOT/f"D/review/{m}").glob("block*.json"))) for m in METHODS}))
    elif which=="control":
        gates=[ROOT/"C/handoff.json",ROOT/"E/admission.json"]
        admitted=any(read(g)["admitted"] for g in gates if g.exists())
        if not admitted and not all(g.exists() for g in gates):raise RuntimeError("An enhancement admission decision is still pending")
        stop=read(ROOT/"D/review/M05-CUR/natural-stop.json")["last_block"]
        if admitted:
            for block in range(max(3,stop+1),5):
                if not all((destination("main","M05-CUR",s,block)/"result.json").exists() for s in SEEDS):
                    run_group("main",["M05-CUR"],block,3,paired_control=True);review("M05-CUR",block)
        write(ROOT/"D/control/complete.json",dict(required=admitted,status="complete" if admitted else "NA"))
    else:
        gate=read(ROOT/("C/handoff.json" if which=="MEM" else "E/admission.json"))
        if gate["admitted"]:
            for block in (3,4):run_group(which,["M05-CUR-"+which],block,3)
        write(ROOT/f"D/{which}/complete.json",dict(status="complete" if gate["admitted"] else "NA",admission=gate))


if __name__=="__main__":
    if sys.argv[1]=="worker":worker(sys.argv[2],sys.argv[3],int(sys.argv[4]),int(sys.argv[5]),"paired-control" in sys.argv[6:])
    else:run(sys.argv[1])
