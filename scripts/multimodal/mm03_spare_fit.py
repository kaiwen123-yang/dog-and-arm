"""Overlap a queued D23 fit with two established native CF32 pools on a shared GPU."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time
import xml.etree.ElementTree as ET

from scripts.multimodal.mm03_b import SEEDS
from scripts.multimodal.mm03_b_parallel import GIB,GPU_HEADROOM,HOST_HEADROOM,GPU_WORK_PER_OPTIMIZER,estimated_row_bytes,host_memory
from scripts.multimodal.mm03_b_rounds import fit_round, low_for, previous, round_bc_spec, stage
from scripts.multimodal.mm03_elastic import busy,eight_compute_headroom,native_pools
from scripts.multimodal.mm03_launch import DEFAULT,alive,now,pid_stamp,read,review_paused,runtime_environment,write


def admission_bounds(cap, ownership, *, bc_only=False):
    """Reserve all remaining incumbent growth plus one supervised group, including its WM."""
    rows = estimated_row_bytes(0,cap["source_decision_rows"])
    host_actor = rows+4*GIB
    gpu_actor = rows+max(GPU_WORK_PER_OPTIMIZER,cap["bridge_workspace_bound_bytes"])
    # Both incumbents retain their full original bridge/native reserve in either mode.
    # The BC-only child cannot enter a bridge or a WM, including after a retry.
    gpu_extra = rows+GPU_WORK_PER_OPTIMIZER if bc_only else max(gpu_actor,cap["wm_admission_gpu_bytes"])
    # The only added method is D23. It has no native pool, and an elastic
    # width loan requires three live native pools. Both incumbents stay at six.
    host_incumbent = host_actor+6*(5*GIB//2)
    gpu_incumbent = max(gpu_actor,rows+3*GIB+6*(3*GIB//2))
    host_growth = sum(max(0,host_incumbent-v["host"]) for v in ownership.values())
    gpu_growth = sum(max(0,gpu_incumbent-v["gpu"]) for v in ownership.values())
    return dict(initial_host=2*host_incumbent+host_actor+HOST_HEADROOM,
                initial_gpu=2*gpu_incumbent+gpu_extra+GPU_HEADROOM,
                live_host=host_growth+host_actor+HOST_HEADROOM,live_gpu=gpu_growth+gpu_extra+GPU_HEADROOM)


def enough_room(cap,limits,free_host,free_gpu):
    return (cap["host_available_bytes"]>=limits["initial_host"] and cap["gpu_free_bytes"]>=limits["initial_gpu"]
            and free_host>=limits["live_host"] and free_gpu>=limits["live_gpu"])


def candidate(root, folder):
    cap=read(folder/"phase_capacity.json")
    cfg=read(root/"resources/worker_targets.json")
    if (cap.get("slots")!=2 or not cap.get("verified_indexed_wm_budget") or "bridge_workspace_bound_bytes" not in cap
            or cap.get("native_workers_per_seed")!=6 or cfg.get("B_CF")!=6
            or cfg.get("workers",cfg).get("B_CF")!=6 or busy(root)):
        return None
    pools=native_pools(root)
    if len(pools)!=2 or any(len(children)!=6 for children in pools.values()):
        return None
    owners={}
    for seed in SEEDS:
        stage=folder/f"H9-WM/seed{seed}/paired"
        log=stage/"native_pool_processes.jsonl"
        if not log.is_file() or not (folder/f"wm/seed{seed}/receipt.json").is_file():
            continue
        for line in reversed(log.read_text().splitlines()):
            owner=json.loads(line)["optimizer_pid"]
            if owner in pools:
                paid=read(stage/"progress.json").get("paid",0)
                if not 16<=paid<365:
                    return None
                owners[seed]=(owner,pools[owner],paid)
                break
    if len(owners)!=2:
        return None
    target=next(s for s in SEEDS if s not in owners)
    if (folder/f"wm/seed{target}/spec.json").exists() or (folder/f"D23/seed{target}/bc/spec.json").exists():
        return None
    load,_,cores=eight_compute_headroom(root)
    if load is None or load>cores-2:
        return None
    xml=ET.fromstring(subprocess.check_output(["nvidia-smi","-i","0","-q","-x"]))
    memory={int(n.findtext("pid")):int(n.findtext("used_memory").split()[0])*2**20
            for n in xml.findall(".//process_info") if n.findtext("pid","").isdigit() and n.findtext("used_memory","").endswith("MiB")}
    free_gpu=int(xml.findtext(".//fb_memory_usage/free").split()[0])*2**20
    ownership={}
    for seed,(owner,children,paid) in owners.items():
        host=gpu=0
        for pid in (owner,*children):
            if pid not in memory:
                return None
            with Path(f"/proc/{pid}/smaps_rollup").open() as stream:
                count=next((int(s.split()[1])*1024 for s in stream if s.startswith("Pss_Anon:")),None)
            if count is None:
                return None
            host+=count
            gpu+=memory[pid]
        ownership[seed]=dict(owner=owner,stamp=pid_stamp(owner),workers=children,paid=paid,host=host,gpu=gpu)
    limits=admission_bounds(cap,ownership)
    free_host=host_memory()[1]
    mode = "group"
    if not enough_room(cap,limits,free_host,free_gpu):
        policy = read(root/"resources/early_d23.json")
        round_number = int(folder.name[1:])
        if not policy.get("bc_only_from_round",float("inf")) <= round_number <= policy.get("bc_only_through_round",round_number):
            return None
        limits = admission_bounds(cap,ownership,bc_only=True)
        if not enough_room(cap,limits,free_host,free_gpu):
            return None
        mode = "bc"
    return dict(mode=mode,target=target,at=now(),observed_cpu=load,ownership=ownership,bounds=limits,free_host=free_host,free_gpu=free_gpu)


def attempt(root, folder):
    output=folder/"early_D23"
    output.mkdir(exist_ok=True)
    with (output/"owner.lock").open("a") as guard:
        try:
            fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            return
        if (output/"admission.json").is_file():
            return
        checks=[]
        for i in range(3):
            item=candidate(root,folder)
            if item is None:
                return
            identity=[(s,v["owner"],v["stamp"],v["workers"]) for s,v in item["ownership"].items()]
            if checks and (identity!=prior or item["mode"]!=checks[-1]["mode"]):
                return
            checks.append(item);prior=identity
            if i<2:
                time.sleep(1)
        state=read(root/"status/B.json")
        if (not alive(state) or (root/"B/candidate_freeze.json").exists()
                or (folder/f"wm/seed{item['target']}/spec.json").exists()):
            return
        seed=item["target"];number=int(folder.name[1:])
        argv=state["argv"];workers=int(argv[argv.index("--workers")+1])
        write(output/"admission.json",dict(at=now(),mode=item["mode"],round=number,seed=seed,measurements=checks,coordinator_pid=state["pid"]))
        started=time.time()
        try:
            # The normal trainer takes its per-seed lock and rechecks each
            # receipt. The original coordinator owns all scoring and selection.
            if item["mode"]=="bc":
                spec=round_bc_spec(root,number,"D23",seed,folder/"members.json",
                                   low_for(root,number,seed),previous(root,number,"D23",seed))
                result=stage(spec)
                write(output/"receipt.json",dict(at=now(),mode="bc",seed=seed,method="D23",
                      started=started,end=time.time(),paid=result["paid"],retained=result["retained"],
                      official_receipt=str(Path(spec["output"])/"receipt.json"),
                      stage_updates={"bc":{"paid":result["paid"],"retained":result["retained"]}}))
                return
            paired=fit_round(root,number,"D23",seed,workers,"C0")
            receipt=read(paired/"receipt.json")
            group=paired.parent
            stages={k:read(group/k/"receipt.json") for k in ("bc","bridge","paired")}
            stages["wm"]=read(folder/f"wm/seed{seed}/receipt.json")
            write(output/"receipt.json",dict(at=now(),seed=seed,method="D23",started=started,end=time.time(),
                  paid=receipt["paid"],retained=receipt["retained"],official_receipt=str(paired/"receipt.json"),
                  stage_updates={k:dict(paid=v["paid"],retained=v["retained"]) for k,v in stages.items()}))
        except (OSError,ValueError,subprocess.CalledProcessError) as error:
            write(output/"error.json",dict(at=now(),detail=str(error),normal_coordinator_owns_recovery=True))


def watch(root):
    policy=root/"resources/early_d23.json"
    last_issue=None
    while (read(policy).get("enabled") and not review_paused(root) and not (root/"B/candidate_freeze.json").exists()
           and not (root/"B/completion.json").exists()):
        try:
            if alive(read(root/"status/B.json")) and read(root/"C/selection.json").get("selected_model_variant")=="CF32":
                folders=(p.parent for p in (root/"B/rounds").glob("r*/phase_capacity.json") if p.parent.name[1:].isdigit())
                latest=max(folders,key=lambda f:int(f.name[1:]),default=None)
                if latest is not None and int(latest.name[1:])>=read(policy)["from_round"] and read(latest/"phase_capacity.json").get("slots")==2:
                    attempt(root,latest)
            last_issue=None
        except (OSError,ValueError,KeyError,ET.ParseError,subprocess.CalledProcessError) as err:
            # Other jobs can end between the process, cgroup and GPU observations.
            if str(err)!=last_issue:
                print(now(),"Deferred optional D23 admission",str(err),flush=True)
            last_issue=str(err)
        time.sleep(8)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=DEFAULT)
    run_root=parser.parse_args().root
    os.environ.pop("PYTHONHOME",None)
    os.environ.update(runtime_environment(run_root),MM03_UNIT="B")
    watch(run_root)
