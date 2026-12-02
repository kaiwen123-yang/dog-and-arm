"""Idempotent D54 work queue, leases, living resource samples and paid receipts."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
from datetime import datetime
from zoneinfo import ZoneInfo
import psutil

from scripts.multimodal.mm05_common import ROOT,REPO,write,read,SEEDS

def now(): return datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds")


def jobs():
    yield ("terminal","mm05_q",[],[], "A/terminal-check.json",0,0)
    yield ("starts","mm05_bank",[],[], "D/bank/ready.json",3,0)
    yield ("parent","mm05_cases",[],["A/terminal-check.json"], "A/A0-initial-parent.json",12,1)
    if (REPO/"scripts/multimodal/mm05_queue.py").exists():
        import importlib
        import scripts.multimodal.mm05_queue as queue
        yield from importlib.reload(queue).jobs()


def sample():
    fields="name,utilization.gpu,memory.used,memory.free,power.draw"
    r=subprocess.run(["nvidia-smi","--query-gpu="+fields,"--format=csv,noheader,nounits"],capture_output=True,text=True)
    vals=r.stdout.strip().split(", ")
    return dict(name=vals[0],busy_pct=int(vals[1]),used_MiB=int(vals[2]),free_MiB=int(vals[3]),power_W=float(vals[4])) if len(vals)==5 else {}


def run():
    lock=(ROOT/"F/supervisor.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    active={};last_sample=0
    while True:
        state={};details={}
        for name,module,args,deps,product,cpus,gpus in jobs():
            result=ROOT/product; lease=ROOT/"F/leases"/(name+".json")
            if name in active and active[name][0].poll() is not None:
                p,stream=active.pop(name);stream.close();rec=read(lease)
                rec.update(returncode=p.returncode,ended=now(),state="settled" if result.exists() and p.returncode==0 else "failed")
                write(lease,rec)
            rec=read(lease) if lease.exists() else {}
            if result.exists():state[name]="settled";continue
            if rec.get("state")=="running":
                try:
                    process=psutil.Process(rec["pid"])
                    live=process.is_running() and abs(process.create_time()-rec["process_start"])<.01 and process.status()!=psutil.STATUS_ZOMBIE
                except psutil.NoSuchProcess: live=False
                if live:
                    state[name]="running";details[name]=dict(pid=rec["pid"],native=cpus,gpu=gpus);continue
                rec.update(state="interrupted",ended=now());write(lease,rec)
            if rec.get("state") in ("failed","interrupted"):
                state[name]=rec["state"];continue
            if not all((ROOT/d).is_file() for d in deps):state[name]="waiting";continue
            used_native=sum(x["native"] for x in details.values())
            used_gpu=sum(x["gpu"] for x in details.values())
            if used_native+cpus>18 or used_gpu+gpus>3:state[name]="ready";continue
            script=REPO/f"scripts/multimodal/{module}.py"
            if not script.is_file():state[name]="implementation_pending";continue
            argv=[sys.executable,"-u","-m","scripts.multimodal."+module,*map(str,args)]
            stream=(ROOT/"logs"/(name+".log")).open("a")
            p=subprocess.Popen(argv,cwd=REPO,stdout=stream,stderr=subprocess.STDOUT)
            active[name]=(p,stream)
            write(lease,dict(state="running",pid=p.pid,process_start=psutil.Process(p.pid).create_time(),argv=argv,
                       started=now(),native=cpus,gpu=gpus,product=str(result)))
            state[name]="running";details[name]=dict(pid=p.pid,native=cpus,gpu=gpus)
        if time.monotonic()-last_sample>=15 or not last_sample:
            hardware=sample();last_sample=time.monotonic()
            with (ROOT/"F/resources.jsonl").open("a") as f:f.write(json.dumps(dict(at=now(),**hardware,running=details))+"\n")
        write(ROOT/"F/status.json",dict(at=now(),supervisor=os.getpid(),states=state,running=details,hardware=hardware))
        if (ROOT/"F/published-final.json").is_file():break
        time.sleep(3)


if __name__=="__main__":
    if sys.argv[-1]=="run":run()
    else:print(json.dumps(read(ROOT/"F/status.json"),indent=2,ensure_ascii=False))
