"""Exact local-task handoffs shared by the GPU branch and the native collector."""
import pickle
from scripts.multimodal.mm05_common import *

def export_start(job,model,d,judge,teacher,m,arm,prev,hist,past,age,unloaded,home,prefix):
    from scripts.multimodal.correction_teacher import capture_physics
    path=Path(job["export_gpu_start"])
    arrays={k:np.array(getattr(d,k)) for k in ("qpos","qvel","act","ctrl","qacc_warmstart","qfrc_applied","xfrc_applied",
               "mocap_pos","mocap_quat","eq_active","time","qfrc_bias")}
    pstate=teacher.snapshot(pending_boundary=True) if teacher and job["group"]=="arm_excursion" else None
    if pstate:
        with path.with_suffix(".pkl").open("wb") as f:pickle.dump(pstate,f,protocol=5)
    with path.with_suffix(".part").open("wb") as f:
        np.savez(f,**arrays,arm=arm,previous=prev,hist=np.stack(hist),past=np.stack(past),age=age,unloaded=unloaded,home=home,
             prefix=prefix,initial_phase=judge.i)
    path.with_suffix(".part").replace(path)


def prepare():
    from scripts.multimodal.mm04_b_native import run,case
    folder=ROOT/"F/low-starts";folder.mkdir(exist_ok=True,parents=True)
    for i in range(40):
        p=folder/f"{i:02d}.npz"
        if p.exists():continue
        job=case(i,"train")|dict(export_gpu_start=str(p),capture_start_only=True,reference_version="v2.1")
        _,stat,_=run(job,collector_root=str(ROOT))
        write(p.with_suffix(".json"),stat)
    # 24 direct frame-zero states require zero integration. Only 16 prefixes are constructed.
    write(folder/"ready.json",dict(native_prefix_constructions=16,frame0_initializations=24,
        paid_native_substeps=sum(read(folder/f"{i:02d}.json")["physics_steps"] for i in range(40))))


if __name__=="__main__":prepare()
