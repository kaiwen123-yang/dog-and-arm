"""The paired 48 starts replay original native held controls on the complete GPU plant."""
from pathlib import Path
import numpy as np

from scripts.multimodal.mm05_common import *


def prepare():
    from scripts.multimodal.mm05_native import read_snapshot,World
    from scripts.multimodal.correction_teacher import restore_physics
    base=ROOT/"F/warp-pair";base.mkdir(exist_ok=True,parents=True)
    for i,p in enumerate(sorted((ROOT/"D/bank").glob("*/bank.json"))):
        dest=base/(p.parent.name+".npz")
        if dest.exists():continue
        case=read(p);src=p.parent/"episode";points=case["points"]
        # Rotate four distinct stage groups per trajectory, covering all six in the 48.
        selected=[next(x for x in points if x["phase_group"]==(i+j)%6 and x["tick"]+32<len(np.load(src/"substeps.npy"))) for j in range(4)]
        snaps=[read_snapshot(x["path"]) for x in selected]
        w=World(snaps[0]["job"]);data=[restore_physics(w.m,s["physics"]) for s in snaps]
        values={k:np.stack([getattr(d,k) for d in data]) for k in
                ("qpos","qvel","act","ctrl","qacc_warmstart","qfrc_applied","xfrc_applied","qfrc_bias","mocap_pos","mocap_quat","eq_active","time")}
        for field,dataset,offset,span in (("normalized","action_clipped",0,32),("native_qpos","qpos",1,32),("native_qvel","qvel",1,32),
              ("native_wheel_min","wheel_load_min",0,32),("native_force","contact",0,32)):
            arr=np.load(src/(dataset+".npy"))
            values[field]=np.stack([arr[q["tick"]+offset:q["tick"]+offset+span] for q in selected])
        np.savez(dest,**values,scene=w.job["scene"],side=w.job["side"],goal=w.job["goal"],
                 paths=[x["path"] for x in selected],groups=[x["phase_group"] for x in selected])


def compare_gpu():
    import torch
    import mujoco as mj
    import mujoco_warp as mw
    import warp as wp
    from learning.b0.physics import build,ActionMap
    from scripts.multimodal.collect_feasibility import teacher_config
    from scripts.multimodal.mm02_physics import scenes
    from learning.multimodal.judge import DoorTaskJudge
    from importlib.metadata import version
    wp.init()
    paired_stream=wp.Stream("cuda:0")
    wp.set_stream(paired_stream)
    torch.cuda.set_stream(wp.stream_to_torch(paired_stream))
    root=ROOT/"F/warp-pair";rows=[]
    for p in sorted(root.glob("*.npz")):
        out=p.with_suffix(".json")
        if out.exists():rows+=read(out)["cases"];continue
        ar=np.load(p);scene,side,goal=str(ar["scene"]),str(ar["side"]),int(ar["goal"])
        cfg=teacher_config(side,goal,scenes()[scene]);m=build(cfg);a=ActionMap(m);count=4
        g=mw.put_model(m);d=mw.make_data(m,nworld=count,nconmax=160,njmax=480)
        cpu=mj.MjData(m);j=DoorTaskJudge(m,cfg,side,goal)
        # All initialized mutable integration fields originate in the same archived native boundary.
        for k in ("qpos","qvel","act","ctrl","qacc_warmstart","qfrc_applied","xfrc_applied","mocap_pos","mocap_quat","eq_active","time"):
            if ar[k].size:
                target=wp.to_torch(getattr(d,k));target.copy_(torch.as_tensor(ar[k].copy(),device="cuda",dtype=target.dtype).reshape_as(target))
        mw.forward(g,d)
        for k in ("qacc_warmstart","qfrc_bias"):
            v=wp.to_torch(getattr(d,k));v.copy_(torch.as_tensor(ar[k].copy(),device="cuda",dtype=v.dtype))
        actions=torch.tensor(ar["normalized"],device="cuda")
        off,scale,fac,gain=[torch.as_tensor(x,device="cuda",dtype=torch.float32) for x in (a.offset,a.scale,a.finger_factor,a.bias_gain)]
        ids=torch.as_tensor(a.actuator_ids,device="cuda",dtype=torch.long);dof=torch.as_tensor(a.dof,device="cuda",dtype=torch.long)
        bias=wp.to_torch(d.qfrc_bias);ctrl=wp.to_torch(d.ctrl)
        servo=torch.empty(count,23,device="cuda")
        # Compile without paying extra unregistered integrations.
        wp.load_module(module=mw.step.__module__,device="cuda")
        from scripts.multimodal.mm05_gpu_env import servo_control
        kernel_args=(wp.from_torch(servo),d.qfrc_bias,wp.array(a.actuator_ids,dtype=int),wp.array(a.dof,dtype=int),
                     wp.array(a.bias_gain,dtype=float),d.ctrl)
        stream=paired_stream
        with wp.ScopedStream(stream):
            with wp.ScopedCapture(force_module_load=False) as capture:
                wp.launch(servo_control,dim=(count,23),inputs=kernel_args,device="cuda")
                mw.step(g,d)
        metrics=[dict(path=str(ar["paths"][k]),phase_group=int(ar["groups"][k]),substeps=0,
                    max_base_error_m=0.,max_joint_error=0.,max_velocity_error=0.,
                    native_bilateral_ticks=0,gpu_bilateral_ticks=0,overflow=0,solver_warnings=0,
                    GPU_physical_failure=None) for k in range(count)]
        judges=[DoorTaskJudge(m,cfg,side,goal) for _ in range(count)]
        from scripts.multimodal.mm05_native import read_snapshot
        from scripts.multimodal.mm02_physics import JUDGE_DYNAMIC
        for k in range(count):
            snap=read_snapshot(str(ar["paths"][k]))
            judges[k].__dict__.update(snap["judge"])
        beforeq=np.array(ar["qpos"]);beforev=np.array(ar["qvel"])
        for t in range(32):
            servo.copy_((off+actions[:,t]*scale)*fac)
            for sub in range(10):
                wp.capture_launch(capture.graph,stream=stream)
                wp.synchronize()
                qs=wp.to_torch(d.qpos).cpu().numpy().copy();vs=wp.to_torch(d.qvel).cpu().numpy().copy()
                for k,data in enumerate(metrics):
                    mw.get_data_into(cpu,m,d,k)
                    judge=judges[k]
                    if not judge.failure and not judge.passed:
                        c=judge.observe(cpu,beforeq[k],beforev[k])
                        if c.both:data["gpu_bilateral_ticks"]+=1
                        if judge.failure:data["GPU_physical_failure"]=judge.failure
                    data["substeps"]+=1
                beforeq,beforev=qs,vs
            for k,data in enumerate(metrics):
                e=np.abs(qs[k]-ar["native_qpos"][k,t])
                data["max_base_error_m"]=max(data["max_base_error_m"],float(np.linalg.norm(e[:3])))
                data["max_joint_error"]=max(data["max_joint_error"],float(e[7:].max()))
                data["max_velocity_error"]=max(data["max_velocity_error"],float(np.max(np.abs(vs[k]-ar["native_qvel"][k,t]))))
                data["native_bilateral_ticks"]+=int((ar["native_force"][k,t]>.01).all())
                if hasattr(d,"overflow"):
                    # Capacity flags, when available, are checked independently from the reference judge.
                    bits=getattr(d,"overflow",None)
                    if bits is not None:
                        mask=int(mw.OverflowType.ALL & ~(mw.OverflowType.ITERATIONS|mw.OverflowType.LS_ITERATIONS))
                        data["overflow"]|=int(wp.to_torch(bits)[k].item())&mask
        write(out,dict(cases=metrics));rows+=metrics
    approved=all(not r["overflow"] and not r["GPU_physical_failure"] and np.isfinite(r["max_joint_error"]) for r in rows)
    write(ROOT/"F/backend-comparison.json",dict(supported=approved,cases=rows,version={k:version(k) for k in ("mujoco","mujoco-warp","warp-lang")},
       native_reused_substeps=sum(r["substeps"] for r in rows),GPU_paid_substeps=sum(r["substeps"] for r in rows),
       selection="Original native teacher segment has no original-judge failure; GPU divergence crossing the same physical termination or a buffer overflow is an unusable transfer pair.",
       reason=None if approved else "GPU/native held-action pair changed the original physical failure verdict or overflowed"))
