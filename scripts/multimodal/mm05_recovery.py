"""Resume job leases without replacing a live process or paying acknowledged updates twice."""
from datetime import datetime
from pathlib import Path
import os
import sys
import psutil
from scripts.multimodal.mm05_common import ROOT,read,write


def reconcile():
    folder=ROOT/"F/attempts";folder.mkdir(parents=True,exist_ok=True)
    for lease in sorted((ROOT/"F/leases").glob("*.json")):
        r=read(lease);state=r.get("state")
        if Path(r["product"]).is_file():continue
        try:
            p=psutil.Process(r["pid"])
            alive=p.status()!=psutil.STATUS_ZOMBIE and abs(p.create_time()-r["process_start"])<.01
        except psutil.NoSuchProcess:alive=False
        if alive or state not in ("failed","interrupted","running"):continue
        suffix=datetime.now().strftime("%Y%m%d%H%M%S%f")
        lease.rename(folder/f"{lease.stem}-{suffix}.json")
        # A coordinator failure receipt is cleared only together with its own stopped worker.
        if lease.stem.startswith("D-"):
            prefix=lease.stem[2:]
            allowed={"main":("M05-BC","M05-RL","M05-CUR"),"starter":("M05-starter",),"control":("M05-CUR",),
                "enhance-MEM":("M05-CUR-MEM",),"enhance-WM":("M05-CUR-WM",)}.get(prefix,())
            for m in allowed:
                for f in (ROOT/"D/cohort-faults").glob(m+"-[1-4].json"):
                    f.rename(folder/(f.stem+"-peer-"+suffix+".json"))
        print("Resume from committed receipts",lease.stem,flush=True)


def status():
    s=read(ROOT/"F/status.json");print(s["at"],"tmux dog-arm-mm05-20261202")
    print("Running:",", ".join(s["running"]))
    failed=[k for k,v in s["states"].items() if v in ("failed","interrupted","implementation_pending")]
    print("Failed or interrupted:",", ".join(failed) if failed else "0")
    for pattern in ("B/L05-*/*/block*/progress.json","D/*/*/*/block*/progress.json","F/GPU/*/block*/progress.json"):
        for p in sorted(ROOT.glob(pattern)):
            r=read(p);v=r["paid"]
            print(str(p.parent.relative_to(ROOT)),v.get("student",v.get("students")),"valid student decisions",r.get("updates",{k:v[k] for k in ("bc","ppo") if k in v}))
    if (ROOT/"F/throughput.json").exists():
        t=read(ROOT/"F/throughput.json");print("Resource window",round(t["window_s"],1),"seconds; GPU",t["gpu_busy_pct"],"percent, CPU",t["average_busy_cpu_cores"],"cores")
    forecast=ROOT/"F/delivery-pace.json"
    if forecast.exists():
        p=read(forecast);floor=p["high_decisions_per_s_required_at_upper"]
        print("High-level students/s over recent window",round(p["recent_high_decisions_per_s"],1),
              "required for all remaining eligible/undecided work",round(floor,1) if floor is not None else "NA",
              "hours reserved for final work",p["planning_final_hours"])
    print("A1:",(ROOT/"A/A1-main-low.json").exists(),"CUR block 2:",(ROOT/"D/CUR-block2.json").exists(),"held-out:",(ROOT/"F/heldout-open.json").exists())

if __name__=="__main__":
    import signal
    signal.signal(signal.SIGPIPE,signal.SIG_DFL)
    if sys.argv[-1]=="status":status()
    else:reconcile()
