"""Count MM07 and other D54 GPU users before admitting an immutable program."""
import contextlib
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from scripts.mm07.common import ROOT, PYTHON, REG, digest, now, read, write
from scripts.mm07.budget import proc_start

def snapshot():
    cg=Path("/sys/fs/cgroup")
    q=subprocess.check_output(["nvidia-smi","--query-gpu=memory.used,memory.total,utilization.gpu","--format=csv,noheader,nounits"],text=True)
    used,total,util=map(int,q.strip().split(","))
    lines=subprocess.check_output(["nvidia-smi","--query-compute-apps=pid,used_memory","--format=csv,noheader,nounits"],text=True)
    return dict(at=now(),gpu_MiB=used,gpu_total_MiB=total,gpu_pct=util,memory_current=int((cg/"memory.current").read_text()),
              memory_limit=int((cg/"memory.max").read_text()),cpu_stat=(cg/"cpu.stat").read_text(),memory_pressure=(cg/"memory.pressure").read_text(),
              disk_free=shutil.disk_usage(ROOT).free,gpu_pids={int(l.split(",")[0]):int(l.split(",")[1]) for l in lines.splitlines() if l.strip()})
def live():
    ans=[]
    for p in (ROOT/"resources/jobs").glob("*.json"):
        r=read(p)
        if proc_start(r["pid"])==r["boot"]:ans.append(r)
    return ans
def run(component,module,key,native,heavy,ram_gib,gpu_mib,args):
    folder=ROOT/"resources/jobs";folder.mkdir(parents=True,exist_ok=True)
    while not (ROOT/"STOP").exists():
        with (folder/"admit.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            rec=live()
            if any(x["key"]==key for x in rec):return
            s=snapshot(); ours={v["pid"] for v in rec}
            outside=sum(mib>=1024 for pid,mib in s["gpu_pids"].items() if pid not in ours)
            oldq=read(ROOT.parent/"mm06-20261203/F/queue.json")["running"]
            oldn=sum(v.get("job",{}).get("native",0) for v in oldq.values())
            ram=s["memory_current"]+ram_gib*2**30
            # Reserve launch footprint until CUDA allocation appears. Existing resident memory is already in the measurement.
            gpu=s["gpu_MiB"]+gpu_mib+sum(max(0,j["gpu_mib"]-s["gpu_pids"].get(j["pid"],0)) for j in rec)
            if native+oldn+sum(x["native"] for x in rec)<=18 and heavy+outside+sum(x["heavy"] for x in rec)<=5 and ram<.85*s["memory_limit"] and gpu<.85*s["gpu_total_MiB"] and s["disk_free"]>5*2**30:
                v=read(ROOT/"components"/(component+".json"));root=Path(v["path"])
                if digest(root/"source.json")!=v["manifest_sha256"]:raise ValueError("Component identity")
                pid=os.getpid()
                write(folder/f"{pid}.json",dict(key=key,pid=pid,boot=proc_start(pid),native=native,heavy=heavy,gpu_mib=gpu_mib,at=now(),
                    component=component,source=v["revision"],ram_gib=ram_gib))
                break
        time.sleep(5)
    else:return
    os.chdir(root)
    os.sched_setaffinity(0,set(sorted(os.sched_getaffinity(0))[:18]))
    os.environ.update(PYTHONPATH=str(root)+":"+str(root/"scripts"),MM07_REV=v["revision"],OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",
       OPENBLAS_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1",PYTHONUNBUFFERED="1",PYTHONDONTWRITEBYTECODE="1",MUJOCO_GL="egl",PYOPENGL_PLATFORM="egl",CUBLAS_WORKSPACE_CONFIG=":4096:8")
    os.execv(PYTHON,[PYTHON,"-u","-m","scripts.mm07."+module,*args])

if __name__=="__main__":
    component,module,key,native,heavy,ram,gpu,*args=sys.argv[1:]
    run(component,module,key,int(native),int(heavy),float(ram),int(gpu),args)
