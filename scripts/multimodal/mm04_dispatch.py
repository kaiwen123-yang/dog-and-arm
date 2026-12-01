"""D54 MM04 dispatcher. One lease per registered job across coordinator restarts."""
import argparse
from collections import Counter
import fcntl
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from scripts.multimodal.mm03_launch import now,read,write,alive,pid_stamp
from scripts.multimodal import mm04_jobs as catalog

ROOT=Path("/root/autodl-tmp/mm04-20261201")
ENV={"OMP_NUM_THREADS":"1","OPENBLAS_NUM_THREADS":"1","MKL_NUM_THREADS":"1",
     "NUMEXPR_NUM_THREADS":"1","PYTHONUNBUFFERED":"1","MUJOCO_GL":"egl","PYOPENGL_PLATFORM":"egl",
     "PYTHONPATH":".:scripts","CUBLAS_WORKSPACE_CONFIG":":4096:8"}
os.environ.update(ENV)

def execute(lease):
    entry=read(lease)
    with lease.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        product=Path(entry["product"])
        if entry["state"]=="settled":
            return
        entry.update(state="running",pid=os.getpid(),pid_stamp=pid_stamp(os.getpid()),started=now())
        write(lease,entry)
        env=dict(os.environ,MM04_JOB_NAME=entry["name"])
        rc=subprocess.call(entry["argv"],env=env)
        if rc==75:
            (lease.parents[1]/"yield"/entry["name"]).unlink(missing_ok=True)
        entry.update(state="yielded" if rc==75 else "settled" if rc==0 and product.exists() else "failed",
                     returncode=rc,ended=now(),receipt=str(product) if product.exists() else None)
        if product.suffix==".json" and product.exists():
            obj=read(product)
            if isinstance(obj,dict):
                entry["actual"]={k:v for k,v in obj.items() if k in
                     ("physics_steps","paid","actual","updates","accounting","budget","BC","ppo_updates",
                      "prefix","active","teacher_substeps","actual_new_integration_steps","recovery_substeps",
                      "actual_control_intervals","paid_updates","student_transitions","completed_updates")}
                if rc==0 and product.name=="actual.json" and obj.get("state")!="completed":
                    entry["state"]="failed"
        write(lease,entry)

def limits():
    out=subprocess.check_output(["nvidia-smi","--query-gpu=memory.total,memory.free,utilization.gpu",
                                  "--format=csv,noheader,nounits"],text=True)
    total,free,util=map(int,out.strip().splitlines()[0].split(","))
    cg=Path("/sys/fs/cgroup")
    ram=(int((cg/"memory.max").read_text())-int((cg/"memory.current").read_text()))/1024**3
    return dict(total_mib=total,free_mib=free,gpu_pct=util,ram_remaining_gib=round(ram,1))

def run(root):
    leases=root/"F/leases"
    leases.mkdir(parents=True,exist_ok=True)
    logs=root/"F/logs"
    logs.mkdir(exist_ok=True)
    guard=(root/"F/coordinator.lock").open("a")
    fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    children={}
    peaks={}
    turn=0
    while True:
        for name,p in list(children.items()):
            if p.poll() is not None:
                children.pop(name)
        importlib.invalidate_caches()
        importlib.reload(catalog)
        jobs=list(catalog.jobs(root))
        state={p.stem:read(p) for p in leases.glob("*.json")}
        live={k:v for k,v in state.items() if v["state"] in ("running","reserved")
              and (alive(v) or k in children)}
        for flag in (root/"F/yield").glob("*"):
            if flag.name not in live and flag.is_file():
                flag.unlink(missing_ok=True)
        native=sum(x["native"] for x in live.values())
        # L-BC exports its fixed policy to the native CPU workers after its
        # 1,024 BC updates. Its dormant CUDA tensors still count in NVML free memory.
        for key,record in live.items():
            if key.startswith("B-block-L-BC-") and read(Path(record["product"]).with_name("progress.json")).get("bc_updates")==1024:
                record["gpu"]=0
        gpu=sum(x["gpu"] for x in live.values())
        hw=limits()
        waiting={}
        for k,v in live.items():
            if v["gpu"]:
                # Conservative combined high-water bound even if per-process NVML is hidden in the container.
                family=k.rsplit("-",1)[0]
                peaks[family]=max(peaks.get(family,0),hw["total_mib"]-hw["free_mib"])
        ready=[]
        for j in jobs:
            if j.name in state and state[j.name]["state"]!="yielded":
                continue
            missing=[str(f) for f in j.needs if not f.exists() or
                     (f.name=="actual.json" and read(f).get("state")!="completed")]
            if missing:
                waiting[j.name]=missing[0]
                continue
            ready.append(j)
        # Round-robin ready lanes. Offline training, closed-loop collection and re-rendering coexist.
        lanes="BCDEAF"
        def lane_family(name):
            if name.startswith("B-block-"):
                return name.rsplit("-",2)[0]
            return name.split("-")[0]+"-"+name.split("-")[1]
        ready.sort(key=lambda j: (j.name!="F-first-success",sum(lane_family(k)==lane_family(j.name) for k in live),
                                  j.name in state, sum(x["name"][0]==j.name[0] for x in live.values()),
                                  (lanes.find(j.name[0])-turn)%len(lanes)))
        # Ask one cooperative trainer to return its slot at an already-paid checkpoint.
        # There are no signals or time-based termination requests.
        cold_waiter=next((j for j in ready if j.gpu and j.name.rsplit("-",1)[0] not in peaks
                          and lane_family(j.name) not in {lane_family(k) for k,v in live.items() if v["gpu"]}),None)
        if gpu>=2 and cold_waiter is not None:
            for k in live:
                if live[k]["gpu"] and k.startswith(("D-r59-","D-main-","B-block-")):
                    flag=root/"F/yield"/k
                    flag.parent.mkdir(exist_ok=True)
                    if not any(flag.parent.iterdir()): flag.touch()
                    break
        admitted=Counter()
        for j in ready:
            if native+j.native>18 or len(live)+j.native>=25 or hw["ram_remaining_gib"]<15+2*(1+sum(admitted.values())):
                continue
            if j.gpu:
                if gpu>=2 and cold_waiter is not None and cold_waiter.name not in live and j.name!=cold_waiter.name:
                    continue
                family=j.name.rsplit("-",1)[0]
                if gpu>=3 or hw["free_mib"]-24576*(1+admitted["gpu"])<12288:
                    continue
                if gpu>=2:
                    existing=[x["name"].rsplit("-",1)[0] for x in live.values() if x["gpu"]]
                    if any(k not in peaks for k in existing): continue
                    # Charge a new stage the full registered 24 GiB slot. For known
                    # stages take the greater of its observed high-water and the slot.
                    envelope=sum(max(24576,peaks[k]) for k in existing)+max(24576,peaks.get(family,0))
                    if envelope+12288>hw["total_mib"]: continue
            # Limit loader transients and share the pool with other ready workpackages.
            if admitted[j.name[0]]>=3 or (j.name.startswith("A-video") and any("A-video" in k for k in live)):
                continue
            entry=dict(name=j.name,state="reserved",time=now(),reserve=j.reserve,argv=j.argv,
                       product=str(j.product),native=j.native,gpu=j.gpu)
            if j.name in state:
                entry["previous_yield"]=state[j.name]["ended"]
                (root/"F/yield"/j.name).unlink(missing_ok=True)
            lease=leases/(j.name+".json")
            write(lease,entry)
            with (logs/(j.name+".log")).open("ab") as log:
                proc=subprocess.Popen([sys.executable,"-m","scripts.multimodal.mm04_dispatch","--execute",str(lease)],
                                      stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            children[j.name]=proc
            live[j.name]=entry
            native+=j.native
            gpu+=j.gpu
            admitted[j.name[0]]+=1
            admitted["gpu"]+=j.gpu
        turn+=1
        counts=Counter(v["state"] for v in state.values())
        write(root/"F/status.json",dict(timestamp=now(),coordinator=os.getpid(),jobs=len(jobs),states=dict(counts),
              running=list(live),native_reserved=native,heavy_gpu_reserved=gpu,hardware=hw,
              observed_combined_gpu_highwater_mib=peaks,waiting=waiting,
              failed=[k for k,v in state.items() if v["state"]=="failed"],
              interrupted=[k for k,v in state.items() if v["state"] in ("running","reserved") and k not in live]))
        if (root/"F/closed.json").is_file() and not live:
            return
        if (root/"F/formal.json").is_file() and not live and not ready:
            write(root/"F/closed.json",dict(completed=now(),formal=str(root/"F/formal.json")))
            return
        time.sleep(5)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=ROOT)
    p.add_argument("--execute",type=Path)
    a=p.parse_args()
    if a.execute: execute(a.execute)
    else: run(a.root)

