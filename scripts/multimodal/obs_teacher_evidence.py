"""Summarize observed label validity, exact substep diagnostics and independent train draws."""
import argparse
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from scripts.multimodal.mm05_common import read,write,digest
from scripts.multimodal.obs_budget import guard
from scripts.multimodal.obs_native import ABI,STREAMS

def report(root):
    out=root/"B/teacher-quality.json"
    with guard(root/"B/teacher-quality.lock"):
        files=sorted((root/"B/full").glob("*/result.json"))
        by={};reasons=Counter();early=0;total=0;keep=0;substeps=0;frame=0;force=[];bc_rows=0
        registry=[];tasks=defaultdict(lambda:[0,0,0])
        for p in files:
            r=read(p);d=r["draw"];ep=p.parent/"episode";tkey=f"{d['side']}{d['goal']}"
            n=tasks[tkey];n[0]+=1;n[1]+=int(r["ordered_event_count"]>=2);n[2]+=int(r["success"])
            a=lambda k:np.load(ep/(k+".npy"),mmap_mode="r")
            phase=a("judge_phase");good=a("high9_valid");shadow=a("shadow_low16_valid");actual=a("actual_executor_feasible");why=a("invalid_reason")
            for i in np.unique(phase):
                mask=phase==i;v=by.setdefault(str(i),Counter())
                v.update(dict(queried=int(mask.sum()),high9_valid=int(np.sum(mask&good)),
                    shadow_low16_valid=int(np.sum(mask&shadow)),actual_executor_feasible=int(np.sum(mask&actual))))
            reasons.update(map(str,why[~good]));early+=int(r["first_shadow_failure_step"] is not None and r["first_shadow_failure_step"]<r["physics_steps"])
            total+=len(good);keep+=int(good.sum());bc_rows+=r["labels"];substeps+=r["paid_substeps"];frame+=r["frames"]
            force.append([r["peak_net_door_n"],r["force_rms_N"],r["force_impulse_Ns"],r["force_over_6N_s"],r["max_tcp_error_m"],r["missing_support_s"]])
            registry.append(dict(index=d["draw_index"],id=d["id"],split=d["split"],task=tkey,pose=d["perturbation"],
                   panel_rgb=d["panel_rgb"],floor_seed=d["floor_seed"],light=d["light"],physics_stream=d["physics_stream"],
                   source=str(p),initial_root_qpos=read(ep/"metadata.json")["initial"]["initial_qpos"][:7]))
        f=np.asarray(force)
        registry_file=root/"B/draw-registry.json"
        write(registry_file,dict(distribution="continuous_pose_independent_appearance_v1",roots=STREAMS,
                pose_siblings_inherit_split=True,draws=registry))
        costs={}
        if len(f):
            for i,k in enumerate(["peak_net_door_N","rms_net_door_N","impulse_Ns","time_above_6N_s","max_TCP_error_m","missing_support_s"]):
                costs[k]=dict(p50=float(np.quantile(f[:,i],.5)),p95=float(np.quantile(f[:,i],.95)),max=float(f[:,i].max()))
        result=dict(teacher_ABI=ABI,completed=len(files),cases_by_task=dict(tasks),task_fields=["attempted","settled","full_success"],
                total_expert_queries=total,high9_valid=keep,retained_BC_labels=bc_rows,
                source="one original causal P6 shadow query at each 20ms boundary on actual solved path",
                early_shadow_failure_episodes=early,high9_invalid_reasons=dict(reasons),judge_phase_validity=by,
                solved_substeps=substeps,original_exposures=frame,physical_outcomes=costs,
                draw_registry=str(registry_file),draw_registry_sha256=digest(registry_file))
        write(out,result);return result
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--root",required=True,type=Path);p.add_argument("--final",action="store_true");a=p.parse_args();r=report(a.root)
    if a.final:
        initial=read(a.root/"B/initial.json")
        assert r["completed"]==initial["actual_attempts"]
        write(a.root/"B/evidence-closed.json",dict(completed=r["completed"],registry_sha256=r["draw_registry_sha256"],quality=str(a.root/"B/teacher-quality.json")))
    print("Retained labeled teacher cases",r["completed"],"valid high-9",r["high9_valid"],"/",r["total_expert_queries"])
