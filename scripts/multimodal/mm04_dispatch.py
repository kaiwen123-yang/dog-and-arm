"""D54 MM04 dispatcher. One lease per registered job across coordinator restarts."""
import argparse
from datetime import datetime
from collections import Counter
import fcntl
from contextlib import nullcontext
from scripts.multimodal.mm04_gpu_slots import heavy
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

VERSION = "phase-slots-v1"


def local_optimizer(name):
    return name.startswith(("B-block-", "B-warm-", "D-r59-", "D-main-"))


def confirmation_inference(name):
    return name.startswith("F-confirm-")


def accounted_native(job):
    # CF's independent physical replicas share the same GPU batch.
    return 2 if job.name.startswith("E-direction-") else job.native


def collector_reservations(root, live):
    total = 0
    elastic = {}
    for name,entry in live.items():
        width = entry["native"]
        if name.startswith("B-block-"):
            ack = read(root/"F/worker-acks"/(name+".json"))
            if (ack and ack.get("wrapper_pid")==entry.get("pid")
                    and ack.get("wrapper_pid_stamp")==entry.get("pid_stamp")):
                target_path = root/"F/worker-targets"/(name+".json")
                target = read(target_path)
                desired = target.get("workers",width)
                # Unacknowledged expansion already owns its slots; a shrink
                # releases them only after all old worker processes have exited.
                width = max(ack["workers"],desired)
                if target and ack.get("request")!=target:
                    width=max(width,target.get("held_until_ack",width))
                elastic[name] = (target_path,desired,entry["native"],width)
        total += width
    return total,elastic


def grant_spare_workers(root, elastic, native, waiting):
    if not elastic:
        return native
    desired={k:v[1] for k,v in elastic.items()}
    if waiting:
        for name,(_,_,base,_) in elastic.items():
            desired[name]=base
    else:
        # 8192 required rows and at most 1500 per complete local case make
        # six the maximum immediately useful lanes for a registered B iteration.
        while native<18:
            eligible=[k for k in elastic if desired[k]<6]
            if not eligible:break
            name=min(eligible,key=lambda k:(desired[k],k))
            desired[name]+=1
            native+=1
    for name,(path,current,_,held) in elastic.items():
        if desired[name]!=current:
            write(path,dict(workers=desired[name],held_until_ack=max(held,desired[name]),source="remaining shared native capacity"))
    return native


def execute(lease):
    entry=read(lease)
    with lease.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        product=Path(entry["product"])
        if entry["state"]=="settled":
            return
        entry.update(state="running",pid=os.getpid(),pid_stamp=pid_stamp(os.getpid()),started=now())
        write(lease,entry)
        root=lease.parents[2]
        env=dict(os.environ,MM04_JOB_NAME=entry["name"],MM04_MODEL_CACHE=str(root/"B/collector-cache"),
                 MM04_CONTACT_ROOT=str(root))
        name = entry["name"]
        if name.startswith(("E-probe-CF32-current-", "E-direction-", "D-main-M-RL-WM-")):
            env["MM04_E_NATIVE_WORKERS"] = "2"
        if name.startswith("F-confirm-"):
            env["MM04_CONFIRM_WORKERS"]=str(max(1,entry["native"]))
        bulk = entry["gpu"] and not local_optimizer(name) and not entry.get("frozen_inference",False)
        with heavy(lease.parents[2]) if bulk else nullcontext():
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
        native,elastic=collector_reservations(root,live)
        legacy_heavy = 0
        bulk = 0
        for key,entry in live.items():
            legacy = entry.get("resource_version") != VERSION
            done_bc = key.startswith("B-block-L-BC-") and read(Path(entry["product"]).with_name("progress.json")).get("bc_updates")==1024
            if legacy and local_optimizer(key) and not done_bc:
                flag=root/"F/yield"/key
                flag.parent.mkdir(exist_ok=True)
                flag.touch(exist_ok=True)
            legacy_heavy += int(bool(legacy and entry["gpu"] and not done_bc))
            bulk += int(bool(not legacy and entry["gpu"] and not local_optimizer(key) and not entry.get("frozen_inference",False)))
        slot_dir = root/"F/gpu-slots"
        slot_dir.mkdir(exist_ok=True)
        cap = slot_dir/"capacity"
        limit = str(max(0,3-legacy_heavy))
        if not cap.exists() or cap.read_text()!=limit:
            tmp=cap.with_suffix(".next")
            tmp.write_text(limit)
            tmp.replace(cap)
        hw=limits()
        waiting={}
        for key,entry in live.items():
            if entry["gpu"]:
                family=key.rsplit("-",1)[0]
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
        # A short-failure PPO seed can spend many physical episodes in one update.
        # Rotate only at paid boundaries, and remember the intended successor until admitted.
        preference=root/"F/next-lane.json"
        requested=read(preference).get("name")
        if requested and (requested in live or not any(j.name==requested for j in ready)):
            preference.unlink(missing_ok=True)
            requested=None
        if not requested and not any((root/"F/yield").glob("*")):
            delayed=sorted((j for j in ready if state.get(j.name,{}).get("state")=="yielded" and local_optimizer(j.name)),
                           key=lambda j: state[j.name]["ended"])
            for j in delayed:
                if native+accounted_native(j)<=18:
                    requested=j.name
                    break
                waited=time.time()-datetime.fromisoformat(state[j.name]["ended"]).timestamp()
                if waited<180: continue
                donors=[(k,e) for k,e in live.items() if lane_family(k)==lane_family(j.name)
                        and e.get("resource_version")==VERSION and e["native"]>=accounted_native(j)
                        and time.time()-datetime.fromisoformat(e.get("started",e["time"])).timestamp()>180]
                if not donors: continue
                donor=min(donors,key=lambda row:row[1]["time"])[0]
                (root/"F/yield"/donor).touch()
                requested=j.name
                break
            if requested:write(preference,dict(name=requested,requested=now()))
        if requested:
            ready.sort(key=lambda j:(j.name!="F-first-success",j.name!=requested))
        # If a new stage needs physics while all workers are held, rotate a duplicate
        # long-running lane at its own checkpoint. Keep a producer for each family.
        pending_bulk=next((j for j in ready if j.gpu and not local_optimizer(j.name)
                           and (confirmation_inference(j.name) or bulk+legacy_heavy<2) and native+accounted_native(j)>18),None)
        if pending_bulk and not any((root/"F/yield").glob("*")):
            candidates=[k for k,e in live.items() if local_optimizer(k) and e.get("resource_version")==VERSION
                        and sum(lane_family(n)==lane_family(k) for n in live)>1]
            if candidates:
                donor=max(candidates,key=lambda k:live[k]["native"])
                (root/"F/yield"/donor).touch()
        admitted=Counter()
        gpu_reserve=ram_reserve=0
        for j in ready:
            need_native=accounted_native(j)
            target=next((candidate for candidate in ready if candidate.name==requested),None)
            if (target and target.name not in live and j.name not in (target.name,"F-first-success")
                    and need_native and native+need_native+accounted_native(target)>18):
                continue
            if native+need_native>18 or len(live)>=22:
                continue
            if j.name.startswith("F-confirm-") and need_native:
                # Extra lanes are optional and already idle. Leave capacity for a
                # simultaneous first-success reload; a single slot can still start.
                need_native=max(1,min(6,16-native,int((hw["ram_remaining_gib"]-15-ram_reserve)//3),
                                      int((hw["free_mib"]-12288-gpu_reserve)//2048)))
            host_request = 4 if j.gpu else 2
            if hw["ram_remaining_gib"]-ram_reserve-host_request<15:
                continue
            request = 0
            if j.gpu:
                is_bulk=not local_optimizer(j.name) and not confirmation_inference(j.name)
                if is_bulk and bulk+legacy_heavy>=2:
                    continue
                # CPU physics and width-one inference share the card. Optimizer
                # bursts obtain a locked slot at execution; reserve actual free
                # memory for each new process until the next device measurement.
                request=3072*need_native if confirmation_inference(j.name) else (24576 if is_bulk else 8192)
                if hw["free_mib"]-gpu_reserve-request<12288:
                    continue
            # Limit loader transients and share the pool with other ready workpackages.
            if admitted[j.name[0]]>=3 or (j.name.startswith("A-video") and any("A-video" in k for k in live)):
                continue
            entry=dict(name=j.name,state="reserved",time=now(),reserve=j.reserve,argv=j.argv,
                       product=str(j.product),native=need_native,gpu=j.gpu,resource_version=VERSION,frozen_inference=confirmation_inference(j.name))
            if j.name in state:
                entry["previous_yield"]=state[j.name]["ended"]
                (root/"F/yield"/j.name).unlink(missing_ok=True)
            if j.name.startswith("B-block-"):
                write(root/"F/worker-targets"/(j.name+".json"),dict(workers=need_native,source="new lease"))
            lease=leases/(j.name+".json")
            write(lease,entry)
            with (logs/(j.name+".log")).open("ab") as log:
                proc=subprocess.Popen([sys.executable,"-m","scripts.multimodal.mm04_dispatch","--execute",str(lease)],
                                      stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            children[j.name]=proc
            live[j.name]=entry
            native+=need_native
            gpu_reserve+=request
            ram_reserve+=host_request
            bulk+=int(bool(j.gpu and not local_optimizer(j.name) and not confirmation_inference(j.name)))
            admitted[j.name[0]]+=1
            admitted["gpu"]+=j.gpu
        turn+=1
        outstanding=any(j.native and j.name not in live and
                        (not j.gpu or local_optimizer(j.name) or confirmation_inference(j.name) or bulk+legacy_heavy<2) for j in ready)
        native=grant_spare_workers(root,elastic,native,outstanding)
        occupied = legacy_heavy
        for i in range(3):
            with (slot_dir/str(i)).open("a+") as token:
                try: fcntl.flock(token, fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError: occupied+=1
        counts=Counter(v["state"] for v in state.values())
        write(root/"F/status.json",dict(timestamp=now(),coordinator=os.getpid(),jobs=len(jobs),states=dict(counts),
              running=list(live),native_reserved=native,heavy_gpu_reserved=occupied,heavy_gpu_limit=3,resident_gpu_lanes=sum(v["gpu"] for v in live.values()),hardware=hw,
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

