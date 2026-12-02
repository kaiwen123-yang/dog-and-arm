"""Recover actual withdrawal states and seed the later curriculum with student-visited states."""
import numpy as np
from scripts.multimodal.mm05_common import *
from scripts.multimodal.mm05_native import read_snapshot,write_snapshot,World
from scripts.multimodal.mm05_rollout import prefix
from scripts.multimodal.mm05_policy import Group
from scripts.multimodal.mm04_de import instruction


def run():
    from scripts.multimodal.mm05_cpu import bind
    bind()
    loc=ROOT/"E/withdrawal";loc.mkdir(parents=True,exist_ok=True)
    report=read(ROOT/"E/touch-complete.json")
    teacher_remaining=245760-report["teacher_substeps"]-sum(read(ROOT/f"E/{s}/probes/index.json")["teacher_recovery_substeps"] for s in SEEDS)
    points=[];teacher_paid=0;student_paid={s:0 for s in SEEDS}
    groups={s:Group(read(ROOT/"A/A0-initial-parent.json")["selected"][str(s)]) for s in SEEDS}
    for bank in sorted((ROOT/"D/bank").glob("*/bank.json")):
        phase=np.load(bank.parent/"episode/judge_phase.npy");t=int(np.flatnonzero(phase==10)[0])
        old=max((p for p in read(bank)["points"] if p["tick"]<t),key=lambda p:p["tick"])
        target=loc/f"{bank.parent.name}-teacher.pkl";cost=(t-old["tick"])*10
        if teacher_paid+cost>teacher_remaining:break
        if not target.exists():
            snap=read_snapshot(old["path"]);w=World(snap["job"]);w.restore(snap);lengths={k:len(v) for k,v in w.writer.arrays.items()}
            while w.ticks<t:w.step(None)
            if w.j.i!=10:raise ValueError("Original withdrawal stage mismatch")
            stage=w.snapshot();stage["writer_parent"]=old["path"]
            stage["arrays"]={k:v[lengths.get(k,0):] for k,v in stage["arrays"].items()}
            write_snapshot(target,stage)
        teacher_paid+=cost
        for idx,s in enumerate(SEEDS):
            file=loc/f"{bank.parent.name}-{s}.pkl"
            prior=report["by_seed"][idx]["training_probe_substeps_with_prior"]
            if prior+student_paid[s]+10>81920:continue
            if not file.exists():
                snap=read_snapshot(target);job=snap["job"]|dict(role="probe",method="E-withdrawal",origin="restored_teacher_start")
                w=World(job);obs=w.restore(snap,True);lengths={k:len(v) for k,v in w.writer.arrays.items()}
                g=groups[s];g.reset({0:instruction(job["side"],job["goal"])})
                prefix(g,0,old|dict(tick=t));f=g.observe({0:obs})[0];after=w.step(f["action"])
                if after["done"]:raise ValueError("Unexpected immediate termination at withdrawal start")
                st=w.snapshot();st["writer_parent"]=str(target)
                st["arrays"]={k:v[lengths.get(k,0):] for k,v in st["arrays"].items()};write_snapshot(file,st)
            student_paid[s]+=10
            points.append(old|dict(path=str(file),source="restored_student_start",actual_phase=10,phase_group=5,
                  tick=t+1,physical_substeps=(t+1)*10,seed=s,raw_snapshot_prefix=True))
    write(loc/"ready.json",dict(points=points,teacher_recovery_substeps=teacher_paid,student_probe_substeps=student_paid,
         remaining_teacher_budget=teacher_remaining-teacher_paid))
if __name__=="__main__":run()
