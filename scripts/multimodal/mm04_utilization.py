"""Measure native MM04 throughput at completed case boundaries and cgroup/GPU load."""
import argparse
import ctypes
from functools import lru_cache
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import subprocess
import time

CG = Path("/sys/fs/cgroup")
HZ = os.sysconf("SC_CLK_TCK")
GIB = 2**30


def stats(path):
    return {k:int(v) for k,v in (line.split() for line in path.read_text().splitlines())}


def stamp():
    return datetime.now(timezone.utc).isoformat()


def proc_snapshot():
    observed={}
    for pid in Path("/proc").glob("[0-9]*"):
        try:
            name=(pid/"comm").read_text().strip()
            if "python" not in name:continue
            argv=(pid/"cmdline").read_bytes().split(b"\0")
            command=[s.decode(errors="replace") for s in argv]
            module=next((s.split(".")[-1] for s in command if s.startswith("scripts.multimodal.mm04_")),"")
            if not module: continue
            info=(pid/"stat").read_text().rsplit(") ",1)[1].split()
            idx=command.index("--stage") if "--stage" in command else -1
            stage=command[idx+1] if idx>=0 else "serve" if "--serve" in command else ""
            observed[int(pid.name)]=(int(info[1]),int(info[19]),int(info[11])+int(info[12]),module,stage,info[0])
        except (OSError,ValueError,IndexError):continue
    return observed


def native_name(pid, p):
    parent,_,_,module,stage,_=p[pid]
    if module=="mm04_de_native":
        up=p.get(parent)
        return "D" if up and up[4] in ("r59","main","evaluate") else "DE-other"
    if module.startswith("mm04_e_native"):return "E"
    if module.startswith("mm04_b_native"):return "B"
    if module=="mm04_c_eval":return "C"
    return None


@lru_cache(maxsize=1)
def nvml_pcie():
    api=ctypes.CDLL("libnvidia-ml.so.1")
    if api.nvmlInit_v2()!=0:return None
    dev=ctypes.c_void_p()
    if api.nvmlDeviceGetHandleByIndex_v2(0,ctypes.byref(dev))!=0:return None
    return api,dev


def link_rates():
    pair=nvml_pcie()
    if pair is None:return {}
    api,dev=pair
    out={}
    for counter,name in ((0,"pcie_tx_mib_s"),(1,"pcie_rx_mib_s")):
        v=ctypes.c_uint()
        if api.nvmlDeviceGetPcieThroughput(dev,counter,ctypes.byref(v))==0:
            out[name]=v.value/1024
    return out


def gpu():
    names=["gpu_busy_pct","memory_io_active_pct","vram_mib","vram_total_mib","power_w","sm_clock_mhz","mem_clock_mhz"]
    q="utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,clocks.sm,clocks.mem"
    output=subprocess.check_output(["nvidia-smi","-i","0","--query-gpu="+q,"--format=csv,noheader,nounits"],text=True)
    return dict(zip(names,[float(x.strip()) for x in output.splitlines()[0].split(",")])) | link_rates()


def receipt_snapshot(root):
    totals=Counter()
    for lane in ("B","D","E"):
        for f in (root/lane).rglob("result.json"):
            try:v=json.loads(f.read_bytes())
            except (OSError,ValueError):continue
            # B emits a block-level sum and individual receipts. Count only native cases.
            if lane=="B" and not ("active" in v and "prefix" in v):continue
            if "physics_steps" not in v:continue
            totals[(lane,"case_count")]+=1
            totals[(lane,"case_physics_substeps")]+=v["physics_steps"]
    for f in (root/"E").rglob("actual.json"):
        try:v=json.loads(f.read_bytes())
        except (OSError,ValueError):continue
        # Native-forward, target recovery and direction probes have disjoint budgets.
        for field in ("extra_recovery_substeps","native_substeps","cf_native_substeps","wm_updates","bridge_updates"):
            if field in v:totals[("E",field)]+=v[field]
    return totals


def quantiles(items):
    nums=sorted(items)
    def q(frac):
        at=(len(nums)-1)*frac;left=math.floor(at)
        return round(nums[left]+(nums[math.ceil(at)]-nums[left])*(at-left),3)
    return {"mean":round(sum(nums)/len(nums),3),"p10":q(.1),"p50":q(.5),"p90":q(.9),"p95":q(.95),"max":nums[-1]}


def published_cases(root,start_utc,end_utc):
    low=datetime.fromisoformat(start_utc).timestamp(); high=datetime.fromisoformat(end_utc).timestamp()
    records=[]
    for lane in ("B","D","E"):
        for f in (root/lane).rglob("result.json"):
            try:
                timestamp=f.stat().st_mtime
                if not low<=timestamp<=high:continue
                v=json.loads(f.read_bytes())
            except (OSError,ValueError):continue
            if "physics_steps" not in v or (lane=="B" and not ("active" in v and "prefix" in v)):continue
            records.append(dict(file=str(f.relative_to(root)),lane=lane,mtime=timestamp,
                collector=v.get("collector"),worker=v.get("worker_pid"),cache_hit=v.get("cache_hit"),
                case_wall_s=v.get("wall_s"),physics_steps=v["physics_steps"],prefix_cache=v.get("prefix_identical_exposures"),
                wrist_reused=v.get("wrist_context_reused"),image_wall_s=v.get("image_wall_s"),teacher_intervals=v.get("teacher_intervals")))
    return records


def case_window(root,summary,end):
    records=published_cases(root,summary["start_utc"],end)
    span=(datetime.fromisoformat(end)-datetime.fromisoformat(summary["start_utc"])).total_seconds()
    ledger={}
    for lane in ("B","D","E"):
        subset=[r for r in records if r["lane"]==lane]
        steps=sum(r["physics_steps"] for r in subset)
        extra=sum(summary["lane_accounting"][lane].get(k,0) for k in ("cf_native_substeps","extra_recovery_substeps","native_substeps"))
        ledger[lane]=dict(receipts=len(subset),episode_substeps=steps,extra_substeps=extra,
            receipts_per_s=len(subset)/span,physics_substeps_per_s=(steps+extra)/span)
    versions=Counter(str(v["collector"]) for v in records if v["lane"]=="B")
    d_counts=Counter("prefix-cache" if v["prefix_cache"] is not None else "pre-cache" for v in records if v["lane"]=="D")
    return records,dict(collector_versions=dict(versions),D_receipt_versions=dict(d_counts),start_utc=summary["start_utc"],end_utc=end,seconds=span,lanes=ledger,
        persistent_B=sum(row["lane"]=="B" and str(row["collector"]).startswith("persistent-") for row in records))


def run(root,label,seconds):
    dest=root/"F/performance"/label
    dest.mkdir(parents=True,exist_ok=False)
    quota,period=(CG/"cpu.max").read_text().split()
    alloc=int(quota)/int(period)
    quota_mem=int((CG/"memory.max").read_text())
    before=receipt_snapshot(root)
    created=stamp()
    g0=stats(CG/"cpu.stat")
    allprocs=proc_snapshot()
    t0=last=time.monotonic()
    data=[]; process_hot=Counter(); wait_sites=Counter(); snapshots=[]
    with (dest/"samples.jsonl").open("x",buffering=1) as log:
        while last-t0<seconds:
            time.sleep(max(0,t0+len(data)+1-time.monotonic()))
            m=gpu()
            now=time.monotonic()
            g=stats(CG/"cpu.stat"); mem=stats(CG/"memory.stat"); frames=proc_snapshot()
            native=Counter(); active=Counter(); blocked=Counter(); stage_cpu=Counter()
            for pid,(ppid,start,ticks,mod,stage,state) in frames.items():
                prev=allprocs.get(pid)
                recorded=bool(prev and prev[1]==start)
                ticks_used=ticks-prev[2] if recorded else ticks if start/HZ>=last-.02 else 0
                used=ticks_used/(HZ*(now-last))
                tag=native_name(pid,frames)
                if tag:
                    if tag=="B" and stage=="serve": native["B_persistent"]+=1
                    native[tag]+=1
                    if used>.05:
                        active[tag]+=1
                        if tag=="B" and stage=="serve":active["B_persistent"]+=1
                if state=="D":blocked[mod]+=1
                if mod in ("mm04_de","mm04_de_native","mm04_b","mm04_b_native","mm04_e_native"):
                    try: site=(Path("/proc")/str(pid)/"wchan").read_text().strip()
                    except OSError:site="exited"
                    wait_sites[mod+":"+site]+=1
                group=tag+"-native" if tag else mod+"/"+stage
                process_hot[group]+=ticks_used/HZ
                stage_cpu[group]+=used
            cores=(g["usage_usec"]-g0["usage_usec"])/1e6/(now-last)
            m.update(seconds=round(now-t0,3),timestamp=stamp(),cgroup_cpu_cores=cores,
                cgroup_cpu_quota_pct=100*cores/alloc, throttled_periods=g["nr_throttled"]-g0["nr_throttled"],
                ram_gib=int((CG/"memory.current").read_text())/GIB,anon_gib=mem["anon"]/GIB,
                file_cache_gib=mem["file"]/GIB,shmem_gib=mem.get("shmem",0)/GIB,
                native_live=sum(native.values())-native["B_persistent"],native_active=sum(active.values())-active["B_persistent"],native_by_lane=dict(native),
                active_by_lane=dict(active),uninterruptible=dict(blocked),observed_cores_by_role=dict(stage_cpu))
            if len(data)%10==0:
                snapshots.append(dict(timestamp=stamp(),compute_apps=subprocess.run(["nvidia-smi",
                    "--query-compute-apps=pid,used_memory","--format=csv,noheader,nounits"],text=True,capture_output=True).stdout.strip(),
                    modules={pid:[v[3],v[4]] for pid,v in frames.items() if not native_name(pid,frames)}))
            data.append(m);log.write(json.dumps(m)+"\n")
            allprocs=frames;g0=g;last=now
    after=receipt_snapshot(root);elapsed=time.monotonic()-t0
    counters={}
    for lane in ("B","D","E"):
        values={field:after[(lane,field)]-before[(lane,field)] for field in
            ["case_count","case_physics_substeps",*(["extra_recovery_substeps","native_substeps","cf_native_substeps","wm_updates","bridge_updates"] if lane=="E" else [])]}
        summed=sum(values.get(field,0) for field in ("case_physics_substeps","extra_recovery_substeps","native_substeps","cf_native_substeps"))
        counters[lane]=dict(**values,receipts_per_second=values["case_count"]/elapsed,physics_substeps_per_second=summed/elapsed)
    d=dict(label=label,start_utc=created,end_utc=stamp(),wall_seconds=elapsed,raw_samples=len(data),
        cpu_quota_cores=alloc,memory_limit_gib=quota_mem/GIB,
        quantiles={k:quantiles([r[k] for r in data]) for k in data[0] if k not in ("timestamp","seconds") and isinstance(data[0][k],(float,int))},
        lane_accounting=counters,sampled_native_active_by_lane={l:quantiles([r["active_by_lane"].get(l,0) for r in data]) for l in ("B","B_persistent","D","E","C","DE-other")},
        observed_cpu_seconds_by_module=process_hot,thread_wait_samples=wait_sites,gpu_process_snapshots=snapshots,
        receipt_note="Differences of published case receipts and E counters during the measurement. Includes work that began before the window and excludes unfinished cases. Process CPU uses sampled PID deltas and can miss short-lived children.",
        bandwidth_note="NVIDIA utilization.memory measures the fraction of time device memory I/O is active. It is not GB/s or percent of peak bandwidth.")
    records,d["completed_in_window"]=case_window(root,d,data[-1]["timestamp"])
    (dest/"published_cases.json").write_text(json.dumps(records,indent=2)+"\n")
    (dest/"summary.json").write_text(json.dumps(d,indent=2)+"\n")
    print(json.dumps({k:d[k] for k in ("label","wall_seconds","lane_accounting")}),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--root",type=Path,required=True)
    p.add_argument("--label",required=True);p.add_argument("--seconds",type=int,default=90)
    args=p.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9_-]+",args.label) or args.seconds<1:p.error("invalid label or sample length")
    run(args.root,args.label,args.seconds)
