"""Paid short solver continuations from one settled draw, including a student divergence and replay."""
import argparse
from pathlib import Path
import numpy as np
from scripts.multimodal.obs_native import World,read_snapshot,write_snapshot,read,write
from scripts.multimodal.obs_budget import attempt,native_slot,settle,guard

def validate(root):
    out=root/"B/restore.json"
    with guard(root/"B/restore.lock"):
        if out.exists():return read(out)
        paths=sorted(p for p in (root/"B/full").glob("*/settled.pkl.zst") if (p.parent/"result.json").is_file())
        if not paths:raise ValueError("An actual retained settled source is required")
        src=paths[0];data=read_snapshot(src);job=data["draw"]
        ep=src.parent/"episode";q=np.load(ep/"qpos.npy",mmap_mode="r");v=np.load(ep/"qvel.npy",mmap_mode="r")
        raw=np.load(ep/"applied_ctrl.npy",mmap_mode="r");tick=int(data["world"]["tick"])
        if len(q)<tick+17:raise ValueError("Source lacks 16 paid controls after the saved state")
        traces=[];target=root/"B/restore-internal.pkl.zst"
        for arm,n in [("original",16),("student-diverge",16),("student-reload",8)]:
            ident="restore-v1-"+arm
            with native_slot(root):
                world=World(root,job)
                try:
                    o=world.restore(read_snapshot(target) if arm=="student-reload" else data)
                    attempt(root,"prefix",ident,n*10)
                    start=o["steps"];rows=[];consumed=0
                    for i in range(n):
                        cmd=o["expert"].copy()
                        if arm!="original":
                            cmd[0]=0.;cmd[1]=.06
                        o=world.step(cmd,source="teacher" if arm=="original" else "student");consumed+=1
                        rows.append((world.d.qpos.copy(),world.d.qvel.copy(),np.copy(world.writer.arrays["applied_ctrl"][-1]),
                                    o["expert"].copy(),world.actual.integral,world.teacher.local.integral))
                        if arm=="student-diverge" and i==7:write_snapshot(target,world.snapshot())
                        if o["done"]:break
                    settle(root,"prefix",ident,o["steps"]-start,consumed,source=str(src),purpose=arm)
                    traces.append(rows)
                finally:world.close()
        a,b,c=traces
        exact_source=all(np.array_equal(r[0],q[tick+i+1]) and np.array_equal(r[1],v[tick+i+1])
                         and np.array_equal(r[2],raw[tick+i],equal_nan=True) for i,r in enumerate(a))
        exact_student=len(b)==16 and len(c)==8 and all(all(np.array_equal(aa,bb,equal_nan=True) for aa,bb in zip(r,s)) for r,s in zip(b[8:],c))
        gap=max(abs(r[4]-r[5]) for r in b)
        result=dict(source_case=str(src.parent/"result.json"),source_snapshot=str(src),controls=[len(x) for x in traces],
                    retained_source_exact_qpos_qvel_ctrl=exact_source,student_reload_exact_qpos_qvel_ctrl_labels_and_integrators=exact_student,
                    max_actual_vs_shadow_integral_difference=gap,passed=bool(exact_source and exact_student and gap>1e-8),
                    control_hz=50,actual_and_shadow_advance_hz=500)
        write(out,result)
        return result

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--root",type=Path,required=True)
    print(validate(p.parse_args().root))
