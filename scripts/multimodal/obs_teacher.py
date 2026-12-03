"""Independent train draws, paired short trials and the 48/64 same-interface teacher gate."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
from pathlib import Path
import time
import numpy as np
from scripts.multimodal.obs_budget import attempt,settle,native_slot,guard,result_root
from scripts.multimodal.obs_native import ABI,World,draw,write_snapshot,read,write


def run_case(root,job,dest,category):
    root=result_root(root);dest=Path(dest)
    cap=10000 if category=="prefix" else 100000
    retain_settle=category=="teacher"
    case_id=job["id"];file=dest/"result.json"
    with guard(dest/"case.lock"):
        if file.exists():
            r=read(file)
        else:
            w=None
            with native_slot(root):
                w=World(root,job)
                w.writer.meta["source"]="teacher"
                try:
                    o=w.observe()
                    attempt(root,category,case_id,cap)
                    write(dest/"draw.json",dict(abi=ABI,draw=job,initial=w.initial))
                    next_report=250;checkpoint_s=0.
                    while not o["done"] and w.j.steps<cap:
                        o=w.step(o["expert"],source="teacher")
                        if w.tick>=next_report:
                            write(dest/"progress.json",dict(steps=w.j.steps,controls=w.tick,phase=w.j.i,shadow=w.teacher.phase,
                                                           teacher_failure=w.teacher.failure,net_force_peak_N=w.j.peak_force))
                            next_report+=250
                        if w.j.i>=2 and retain_settle and not w.settled_saved and not o["done"]:
                            before=time.perf_counter();write_snapshot(dest/"settled.pkl.zst",w.snapshot());checkpoint_s+=time.perf_counter()-before
                            w.settled_saved=True
                        if category=="prefix" and w.j.i>=int(job.get("prefix_phase",2)):break
                    r=w.finish(dest,truncated=not o["done"])
                    r.update(checkpoint_s=checkpoint_s,settled_checkpoint=str(dest/"settled.pkl.zst") if w.settled_saved else None,
                             truncation_reason=("measured_prefix_exit" if category=="prefix" and w.j.i>=int(job.get("prefix_phase",2)) else
                             "physical_budget" if not o["done"] else None))
                    write(file,r)
                finally:
                    w.close()
        settle(root,category,case_id,r["paid_substeps"],r["paid_decisions"],result=str(file))
        return r


def run_one(args):
    root,stage,index,look=args
    prefix=stage=="prefix"
    job=draw("train",index+10000 if prefix else index)
    job.update(id=f"B-{'prefix' if prefix else 'full'}-{index:04d}",look=look,method="P6-high/actual-local-v1",role="prefix" if prefix else "teacher")
    path=root/"B"/("prefix" if prefix else "full")/f"{index:04d}"
    row=run_case(root,job,path,"prefix" if prefix else "teacher")
    return dict(path=str(path/"result.json"),index=index,nav=row["ordered_event_count"]>=2,full=row["success"],
                substeps=row["paid_substeps"],seconds=row["wall_s"],render_s=row["render_s"],io_s=row["io_s"],
                side=job["side"],goal=job["goal"],reason=(row["first_failure"] or {}).get("reason"),
                shadow=row["shadow_failure"],validity=row["validity_by_phase"])


def drive(root,stage,width,look):
    root=result_root(root)
    target=root/f"B/{stage}.json"
    with guard(root/f"B/{stage}.lock"):
        if target.exists():return read(target)
        if stage=="initial":
            prefix=read(root/"B/prefix.json");gate=read(root/"B/gate.json")
            if not prefix["passed"] or not gate["passed"]:
                out=dict(actual_attempts=gate["attempts"],expanded=False,passed=False,reason="same-interface feasibility below registered gate",
                         nav=[prefix["successes"],prefix["attempts"]],full=[gate["successes"],gate["attempts"]])
                write(target,out);return out
        if stage=="gate" and (root/"A/selection.json").exists():
            selected=read(root/"A/selection.json")
            look=selected.get("selected",look) if isinstance(selected.get("selected"),str) else look
        if stage=="initial":look=gate["look"]
        n={"prefix":48,"gate":64,"initial":512}[stage]
        with ProcessPoolExecutor(max_workers=width,mp_context=mp.get_context("spawn")) as ex:
            pending=list(ex.map(run_one,[(root,stage,i,look) for i in range(n)]))
        metric="nav" if stage=="prefix" else "full";yes=sum(r[metric] for r in pending)
        out=dict(look=look,abi=ABI,attempts=n,actual_attempts=n,successes=int(yes),metric=metric,
                 passed=yes>=({"prefix":46,"gate":58,"initial":0}[stage]),cases=pending,
                 failures=dict(Counter(r["reason"] or "completed/short-prefix" for r in pending)),paid_substeps=sum(r["substeps"] for r in pending))
        if stage=="gate":
            window=pending[:20]
            out["throughput_measured"]=dict(attempts=20,actual_substeps=sum(x["substeps"] for x in window),
                total_case_wall_s=sum(x["seconds"] for x in window),total_render_s=sum(x["render_s"] for x in window),
                total_save_s=sum(x["io_s"] for x in window),dimension="summed per-case measurements under actual pooling")
        if stage in ("gate","initial"):
            from scripts.multimodal.obs_teacher_evidence import report
            report(root)
        write(target,out);return out


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",required=True,type=Path);p.add_argument("--stage",required=True,choices=["prefix","gate","initial"])
    p.add_argument("--workers",type=int,choices=range(1,19),default=6);p.add_argument("--look",default="look0")
    a=p.parse_args();drive(a.root,a.stage,a.workers,a.look)
