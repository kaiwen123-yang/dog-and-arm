"""Deploy new collectors at a previously unallocated budget boundary, preserving every paid row."""
import fcntl
import os
import sys
import time
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import psutil
from scripts.multimodal.mm05_common import ROOT,read,write,digest

BASE=ROOT/"F/performance/collector-handover-v1"
def now():return datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds")


def reserve(name):
    receipt=BASE/(name+".json")
    if receipt.exists():return read(receipt)
    lease=ROOT/f"F/leases/{name}.json"
    info=read(lease)
    if info["state"]!="running":return None
    if name=="D-starter":
        # Seed 1702 has whole 8,192-row slices. At slice entry all earlier optimizers have acknowledged.
        folder=ROOT/"D/starter/M05-starter/1702/block1"
        seen=[int(p.name) for p in (folder/"rollouts").iterdir() if p.name.isdigit()]
        n=((max(seen)+4+31)//32)*32
        if n>=1024:return None
        target=folder/f"rollouts/{n:05d}"
        previous=folder/f"rollouts/{n-1:05d}/consumed.json"
    elif name=="F-GPU":
        full=max((ROOT/"F/GPU").glob("*/block*/full.pt"),key=lambda f:f.stat().st_mtime_ns)
        folder=full.parent
        seen=[int(p.name[7:]) for p in folder.glob("rollout[0-9][0-9][0-9]")]
        n=max(seen)+2
        if n>=128:return None
        target=folder/f"rollout{n:03d}"
        previous=folder/f"rollout{n-1:03d}/consumed.json"
    else:
        _,_,method,seed,block=name.split("-")
        folder=ROOT/f"B/L05-{method}/{seed}/block{block}"
        seen=[int(p.name[7:]) for p in folder.glob("rollout[0-9][0-9][0-9]")]
        n=max(seen)+2
        if n>=128:return None
        target=folder/f"rollout{n:03d}"
        previous=folder/f"rollout{n-1:03d}/consumed.json"
    row=dict(name=name,requested=now(),old_pid=info["pid"],start_identity=info["process_start"],boundary=n,
        folder=str(folder),target=str(target),previous=str(previous),state="reserved")
    # O_EXCL cannot displace any work directory. Only this MM05 writer can reach this allocation.
    with target.open("x") as f:f.write("MM05 administrator reserved the next unstarted work directory for a checkpoint handover.\n")
    row["inode"]=target.stat().st_ino
    write(receipt,row)
    return row


def release(receipt,row):
    name=row["name"];lease=ROOT/f"F/leases/{name}.json";folder=Path(row["folder"])
    target=Path(row["target"]);n=row["boundary"]
    if row["state"]!="reserved":return
    try:
        p=psutil.Process(row["old_pid"])
        if abs(p.create_time()-row["start_identity"])<.01 and p.status()!=psutil.STATUS_ZOMBIE:return
    except psutil.NoSuchProcess:pass
    info=read(lease)
    if info["pid"]!=row["old_pid"] or info["state"] not in ("failed","interrupted"):return
    log=ROOT/"logs"/("D-starter-M05-starter-b1.log" if name=="D-starter" else name+".log")
    if "FileExistsError" not in log.read_text(errors="replace")[-10000:] or str(target) not in log.read_text(errors="replace")[-10000:]:
        raise RuntimeError(f"Different cause for {name}; leave the lease and checkpoint intact")
    import torch
    cp=torch.load(folder/"full.pt",map_location="cpu",weights_only=False)
    paid=cp["paid"]
    count=paid["students"] if name in ("D-starter","F-GPU") else paid["student"]
    expected=n*(256 if name=="D-starter" else 8192)
    if count!=expected or not Path(row["previous"]).is_file():raise ValueError((name,count,expected))
    if cp["unconsumed_queue_ids"]:raise ValueError("Unacknowledged update at handover")
    if target.is_dir() or target.stat().st_ino!=row["inode"]:raise RuntimeError("Reservation ownership changed")
    frozen=BASE/(name+"-parent.pt");os.link(folder/"full.pt",frozen)
    target.rename(BASE/(name+"-reservation.txt"))
    if name=="D-starter":
        fault=ROOT/"D/cohort-faults/M05-starter-1.json"
        if fault.exists():fault.rename(BASE/(name+"-previous-wrapper.json"))
    row.update(state="released",released=now(),retained=count,expected=expected,checkpoint=str(frozen),sha256=digest(frozen),
        previous_consumption=read(row["previous"]),discarded_rows=0,repeated_optimizer_updates=0)
    write(receipt,row)
    lease.rename(BASE/(name+"-previous-lease.json"))
    print(now(),name,"resuming at",count,flush=True)


def main(names):
    BASE.mkdir(exist_ok=True,parents=True)
    with (BASE/"watcher.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        watched=[]
        for n in names:
            row=reserve(n)
            if row:watched.append(BASE/(n+".json"))
        while watched:
            remaining=[]
            for receipt in watched:
                row=read(receipt);release(receipt,row)
                if read(receipt)["state"]=="reserved":remaining.append(receipt)
            watched=remaining
            if watched:time.sleep(2)
if __name__=="__main__":main(sys.argv[1:])
