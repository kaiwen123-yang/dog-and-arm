"""Assign resident environments at shared paid cohort boundaries, separately from busy-core reservations."""
import fcntl
from pathlib import Path
import psutil

from scripts.multimodal.mm05_common import ROOT,read,write


def width(stage,block,seed,rotation,default):
    if not (ROOT/"F/cpu-pool.json").is_file():return default
    name="pilot" if stage=="starter" else "comparison"
    path=ROOT/f"D/shared-cohorts/{name}/block{block}/{seed}.json"
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.with_suffix(".lock").open("a") as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        old=read(path) if path.exists() else {}
        key=str(rotation)
        if key in old:return old[key]
        minimum=max([default,*old.values()])
        gpu=read_status()
        allow=(int(Path("/sys/fs/cgroup/memory.max").read_text())-int(Path("/sys/fs/cgroup/memory.current").read_text())>16*2**30
               and gpu.get("free_MiB",0)>12*1024)
        if rotation==0 and block==1:desired=3
        elif rotation<3 and block==1:desired=5
        else:desired=6
        result=max(minimum,desired if allow else minimum)
        old[key]=result;write(path,old)
        return result


def read_status():
    p=ROOT/"F/status.json"
    return read(p).get("hardware",{}) if p.exists() else {}


def main_methods():
    lease=ROOT/"F/leases/D-main.json"
    if not lease.exists():return 3
    r=read(lease)
    if r.get("state")!="running":return 3
    try:
        p=psutil.Process(r["pid"])
        if abs(p.create_time()-r["process_start"])>=.01:return 3
        n=0
        for child in p.children():
            cmd=child.cmdline()
            if "scripts.multimodal.mm05_task" in cmd and "worker" in cmd:n+=1
        return max(1,n) if n else 3
    except psutil.NoSuchProcess:return 3


def reservations(entries):
    if not (ROOT/"F/cpu-pool.json").is_file():return entries
    out=[]
    for name,module,args,deps,product,cpu,gpu in entries:
        # CPU quantum admission only. All actual integrations run on the 18-core native affinity set.
        # A block can retain idle worlds and all three states share the same recorded width schedule.
        if name.startswith(("B-L05-BC-","B-L05-PPO-")):cpu=2
        elif name=="D-main":cpu=3*main_methods()
        elif name in ("D-starter","D-control","D-enhance-MEM","D-enhance-WM"):cpu=3
        out.append((name,module,args,deps,product,cpu,gpu))
    return out
