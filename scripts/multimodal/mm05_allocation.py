"""Assign resident environments at shared paid cohort boundaries, separately from busy-core reservations."""
import fcntl
import time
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


def measured_native():
    """Observe only the CPU time of native processes owned by the live MM05 leases."""
    from scripts.multimodal.mm05_cpu import WORKERS
    file=ROOT/"F/native-cpu-usage.json"
    old=read(file) if file.exists() else {}
    now=time.time();elapsed=now-old.get("epoch",now)
    if old and elapsed<20:return old
    state=ROOT/"F/status.json"
    active=read(state)["running"] if state.exists() else {}
    ticks={};jobs={}
    for name,v in active.items():
        try:
            parent=psutil.Process(v["pid"]);total=0.;count=0
            lease=ROOT/"F/leases"/(name+".json")
            if not lease.exists() or abs(parent.create_time()-read(lease)["process_start"])>=.01:continue
            for p in [parent,*parent.children(recursive=True)]:
                args=p.cmdline()
                if not any(a in WORKERS for a in args):continue
                identity=f"{p.pid}-{p.create_time()}"
                cpu=sum(p.cpu_times()[:2]);ticks[identity]=cpu;count+=1
                if elapsed>0 and identity in old.get("ticks",{}):total+=(cpu-old["ticks"][identity])/elapsed
            previous=old.get("jobs",{}).get(name,{}).get("busy")
            smoothed=total if previous is None else .75*previous+.25*total
            jobs[name]=dict(resident=count,busy=max(0.,smoothed),window_cores=total)
        except (psutil.NoSuchProcess,ProcessLookupError):continue
    result=dict(epoch=now,ticks=ticks,jobs=jobs,window_s=elapsed)
    write(file,result);return result


def reservations(entries):
    if not (ROOT/"F/cpu-pool.json").is_file():return entries
    usage=measured_native().get("jobs",{})
    out=[]
    for name,module,args,deps,product,cpu,gpu in entries:
        if name.startswith("F-success-"):
            out.append((name,module,args,deps,product,0,gpu));continue
        if name.startswith(("B-L05-BC-","B-L05-PPO-")):minimum,maximum,initial=1.5,3.,1.8
        elif name=="D-main":
            n=main_methods();minimum,maximum,initial=1.4*n,5.*n,1.8*n
        elif name in ("D-starter","D-control","D-enhance-MEM","D-enhance-WM"):minimum,maximum,initial=1.7,5.,2.4
        else:out.append((name,module,args,deps,product,cpu,gpu));continue
        measured=usage.get(name,{})
        if measured.get("resident",0):
            cpu=round(max(minimum,min(maximum,measured["busy"]+.2)),2)
        else:cpu=initial
        out.append((name,module,args,deps,product,cpu,gpu))
    return out
