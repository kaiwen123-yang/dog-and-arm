"""Measure cgroup CPU work, committed learner throughput and the GPU in the same window."""
from datetime import datetime
import json
from pathlib import Path
import subprocess
import time
from scripts.multimodal.mm05_common import ROOT,read,write


def sample():
    path=ROOT/"F/throughput.json"
    old=read(path) if path.exists() else {}
    wall=time.time()
    if wall-old.get("sample_epoch",0)<20:return
    curves={}
    for pattern,group in (("B/L05-*/*/block*/progress.json","B"),("D/*/*/*/block*/progress.json","D"),
                          ("F/GPU/*/block*/progress.json","GPU")):
        for p in ROOT.glob(pattern):
            j=read(p)["paid"]
            name="/".join(p.relative_to(ROOT).parts[:-1])
            curves[name]=dict(group=group,students=j.get("student",j.get("students",0)),
                active_substeps=j.get("student_substeps",j.get("substeps",0)),
                physical_substeps=j.get("physics",j.get("all_solver_substeps",j.get("substeps",0))))
    ds=sum(x["students"] for x in curves.values());sub=sum(x["active_substeps"] for x in curves.values())
    cpu=dict(x.split() for x in Path("/sys/fs/cgroup/cpu.stat").read_text().splitlines())
    cpu_s=int(cpu["usage_usec"])*1e-6;elapsed=wall-old.get("sample_epoch",wall)
    g=subprocess.check_output(["nvidia-smi","--query-gpu=utilization.gpu,memory.used,power.draw","--format=csv,noheader,nounits"],text=True).strip().split(", ")
    payload=dict(sample_epoch=wall,cpu_s=cpu_s,window_s=elapsed,
       average_busy_cpu_cores=(cpu_s-old["cpu_s"])/elapsed if elapsed else None,
       students=ds,student_substeps=sub,committed_decisions_per_s=(ds-old["students"])/elapsed if elapsed else None,
       active_substeps_per_s=(sub-old["student_substeps"])/elapsed if elapsed else None,
       ram_bytes=int(Path("/sys/fs/cgroup/memory.current").read_text()),gpu_busy_pct=int(g[0]),gpu_MiB=int(g[1]),
       power_W=float(g[2]),curves=curves,definition="increments of durably committed valid samples; batch commits may be outside a short observation window")
    write(path,payload)
    with (ROOT/"F/throughput.jsonl").open("a") as f:f.write(json.dumps(payload)+"\n")
