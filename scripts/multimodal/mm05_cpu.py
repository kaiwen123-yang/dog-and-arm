"""Share an 18-core native pool among resident worlds that frequently wait for GPU actions."""
import os
import time
from pathlib import Path

from scripts.multimodal.mm05_common import ROOT,REPO,read,write

CONFIG=ROOT/"F/cpu-pool.json"
WORKERS={"scripts.multimodal.mm05_low_native","scripts.multimodal.mm05_native","scripts.multimodal.mm05_withdrawal","scripts.multimodal.mm05_touch"}


def bind():
    if CONFIG.exists():
        os.sched_setaffinity(0,set(read(CONFIG)["native_cpus"]))


def use_existing():
    import psutil
    cfg=read(CONFIG);cpus=set(cfg["native_cpus"]);owned=[]
    for lease in (ROOT/"F/leases").glob("*.json"):
        rec=read(lease)
        if rec.get("state")!="running":continue
        try:
            p=psutil.Process(rec["pid"])
            if abs(p.create_time()-rec["process_start"])>=.01:continue
            for child in [p,*p.children(recursive=True)]:
                cmd=child.cmdline()
                if Path(child.cwd())!=REPO or "-m" not in cmd:continue
                i=cmd.index("-m")
                if i+1>=len(cmd) or cmd[i+1] not in WORKERS:continue
                # Restrict all existing native threads and keep unrelated jobs untouched.
                for thread in child.threads():
                    try:os.sched_setaffinity(thread.id,cpus)
                    except ProcessLookupError:continue
                owned.append(child.pid)
        except (psutil.NoSuchProcess,ProcessLookupError):continue
    return owned


def configure():
    import psutil
    if not CONFIG.exists():
        allowed=os.sched_getaffinity(0)
        # On D54 the dedicated GPU is attached to NUMA node 0.
        local=set()
        for entry in Path("/sys/devices/system/node/node0/cpulist").read_text().strip().split(","):
            lo,*hi=map(int,entry.split("-"));local.update(range(lo,(hi[0] if hi else lo)+1))
        utilization=psutil.cpu_percent(interval=1.,percpu=True)
        distinct={}
        for c in sorted(allowed & local,key=lambda x:(utilization[x],x)):
            topo=Path(f"/sys/devices/system/cpu/cpu{c}/topology")
            core=(int((topo/"physical_package_id").read_text()),int((topo/"core_id").read_text()))
            distinct.setdefault(core,c)
        cpus=sorted(list(distinct.values())[:18])
        if len(cpus)!=18:raise RuntimeError("D54 native pool requires 18 distinct local cores")
        write(CONFIG,dict(native_cpus=cpus,host_allocation_vcpu=25,native_concurrent_cpu_cap=18,
            B_resident_per_learner=3,B_reserved_busy_core_equivalents=2,
            reason="Keep independent worlds alive across pipe/GPU waits; Linux caps actual native CPU concurrency on the shared affinity set."))
    cfg=read(CONFIG);cfg["bound_existing_pids"]=use_existing();write(CONFIG,cfg)
    print("native cores",cfg["native_cpus"],"bound workers",len(cfg["bound_existing_pids"]))


if __name__=="__main__":configure()
