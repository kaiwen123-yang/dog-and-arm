"""Construct the twelve registered training teachers once and validate physical/causal starts."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

from scripts.multimodal.mm05_common import *
from scripts.multimodal.mm05_native import World,write_snapshot,read_snapshot

GROUPS=((0,1),(2,),(3,),(4,5),(6,7,8),(9,10,11))


def build_one(arg):
    scene,side,goal=arg
    name=f"{scene}-{side}{goal}";dest=ROOT/"D/bank"/name
    if (dest/"bank.json").exists():return read(dest/"bank.json")
    job=dict(id=name,role="teacher",method="registered-P6",side=side,goal=goal,scene=scene)
    world=World(job);obs=world.observe();saved=[];count={};starts={}
    while not obs["done"]:
        phase=next(i for i,g in enumerate(GROUPS) if obs["phase"] in g)
        age=world.ticks-starts.setdefault(phase,world.ticks)
        if age in (0,25) and count.get(phase,0)<2:
            path=dest/f"group{phase}-{age:02d}.pkl"
            write_snapshot(path,world.snapshot())
            saved.append(dict(path=str(path),phase_group=phase,tick=world.ticks,physical_substeps=world.j.steps,
                actual_phase=world.j.i,scene=scene,side=side,goal=goal,source="restored_teacher_start"))
            count[phase]=count.get(phase,0)+1
        obs=world.step(None)
    row=world.finish(dest,True,False)
    # Compare a bounded set of true suffixes to the retained original continuation.
    # Three scenes x four tasks = 12 starts, plus one extra per nominal task = 16.
    candidates=[p for p in saved if p["tick"]+16<=world.ticks]
    check=[candidates[(list(TRAIN).index(scene)*4+TASKS.index((side,goal)))%len(candidates)]]
    if scene==TRAIN[0] and len(candidates)>1:check.append(candidates[-1 if candidates[-1]!=check[0] else 0])
    checks=[]
    for p in check:
        snap=read_snapshot(p["path"]);w=World(job);w.restore(snap)
        initial=int(p["tick"]);max_q=max_v=0.;same=True
        for k in range(16):
            before=w.j.steps;end=w.step(None)
            max_q=max(max_q,float(np.abs(w.d.qpos-world.writer.arrays["qpos"][initial+k+1]).max()))
            max_v=max(max_v,float(np.abs(w.d.qvel-world.writer.arrays["qvel"][initial+k+1]).max()))
            same &= bool(np.array_equal(w.writer.arrays["action_clipped"][-1],world.writer.arrays["action_clipped"][initial+k]))
            if end["done"]:break
        checks.append(dict(start=p["path"],ticks=k+1,substeps=w.j.steps-snap["judge"]["steps"],
                    qpos_error=max_q,qvel_error=max_v,action_equal=same,passed=same and max_q<1e-9 and max_v<1e-8))
    out=dict(teacher=row,points=saved,restore_checks=checks)
    write(dest/"bank.json",out);return out


def main():
    jobs=[(c,s,g) for c in TRAIN for s,g in TASKS]
    with ProcessPoolExecutor(3) as pool: rows=list(pool.map(build_one,jobs))
    checks=[x for r in rows for x in r["restore_checks"]]
    points=[p for r in rows for p in r["points"]]
    write(ROOT/"D/bank/verification.json",dict(checks=checks,teacher_substeps=sum(r["teacher"]["paid_substeps"] for r in rows),
        new_validation_substeps=sum(x["substeps"] for x in checks),reference_continuations_within_teacher_budget=True))
    if not all(x["passed"] for x in checks):raise RuntimeError("Native snapshot mismatch; see verification.json")
    write(ROOT/"D/bank/ready.json",dict(points=points,teacher_episodes=len(rows),validated_starts=len(checks),source="train only"))


if __name__=="__main__":main()
