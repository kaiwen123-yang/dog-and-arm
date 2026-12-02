"""Summarize registered work from completed receipts, preserving separate physical and student denominators."""
from collections import Counter,defaultdict
import numpy as np
from scripts.multimodal.mm05_common import ROOT,SEEDS,read,write


def trainings():
    rows=[]
    for pattern,kind in (("B/L05-*/*/block*/result.json","B"),("F/GPU/*/block*/result.json","GPU"),
                         ("D/*/*/*/block*/result.json","D")):
        for path in sorted(ROOT.glob(pattern)):
            r=read(path);paid=r["paid"];seed=int(path.parts[-3]);block=int(path.parent.name[5:])
            method=path.parts[-4] if kind!="GPU" else "L05-PPO-GPU"
            stage=path.parts[-5] if kind=="D" else kind
            n=paid.get("students",paid.get("student"))
            expected=1048576 if kind in ("B","GPU") else (262144 if stage=="starter" else 524288)
            if n!=expected:raise ValueError(("incomplete registered chain",str(path),n,expected))
            updates=r.get("updates",{k:paid[k] for k in ("bc","ppo") if k in paid})
            if updates["bc"]!=expected//(1024 if kind in ("B","GPU") else 256):raise ValueError(("BC quota",path))
            if kind in ("B","GPU"):
                if updates["ppo"]!=(4096 if "PPO" in method else 0):raise ValueError(("PPO quota",path))
            elif method!="M05-BC":
                if (updates["critic"],updates["actor_td3"])!=(expected//32,expected//64):raise ValueError(("TD3 quota",path))
                if "CUR" in method and paid["frame0"]*2!=expected:raise ValueError(("curriculum quota",path))
            rows.append(dict(stage=stage,method=method,seed=seed,block=block,student_decisions=n,
                student_substeps=paid.get("student_substeps",paid.get("substeps")),
                solver_substeps=paid.get("physics",paid.get("all_solver_substeps",paid.get("substeps"))),
                masked_GPU_tail_substeps=paid.get("masked_post_terminal_substeps",0),updates=updates,
                retained_committed_decisions=n,rolled_back_committed_decisions=r.get("rolled_back",0),
                partial_terminations=paid.get("short_terminals",paid.get("short_terminal",0)),
                frame0=paid.get("frame0"),restored=paid.get("restored"),receipt=str(path)))
    return rows


def conditional_work(rows):
    decisions={}
    for label,gate in (("MEM","C/handoff.json"),("WM","E/admission.json")):
        passed=read(ROOT/gate)["admitted"]
        expected=6 if passed else 0
        material=[r for r in rows if r["stage"]==label]
        if len(material)!=expected:raise ValueError(("admitted fork",label,len(material),expected))
        controls=[r for r in rows if r["method"]=="M05-CUR" and r["block"] in (3,4)]
        if passed and len(controls)!=6:raise ValueError("Missing same-budget CUR controls")
        decisions[label]=dict(admitted=passed,status="completed" if passed else "NA",
            blocks=len(material),student_decisions=sum(r["student_decisions"] for r in material) if passed else None,
            paired_control_decisions=sum(r["student_decisions"] for r in controls) if passed else None,
            screening_receipt=str(ROOT/gate))
    if len([r for r in rows if r["stage"]=="B"])!=12:raise ValueError("Missing native low blocks")
    if len([r for r in rows if r["stage"]=="starter"])!=3:raise ValueError("Missing pilot seeds")
    gpu=read(ROOT/"F/GPU-result.json")
    if gpu["status"]=="complete" and len([r for r in rows if r["stage"]=="GPU"])!=6:
        raise ValueError("Missing registered GPU PPO block")
    for seed in SEEDS:
        for method in ("L05-BC","L05-PPO"):
            for block in (1,2):
                d=ROOT/f"B/{method}/{seed}/block{block}/development"
                if len(list(d.glob("[0-9][0-9]/result.json")))!=40:raise ValueError(("native 40-case suite",d))
        if gpu["status"]=="complete" and len(list((ROOT/f"F/GPU/{seed}/block2/native-final").glob("[0-9][0-9]/result.json")))!=40:
            raise ValueError(("GPU transfer to native",seed))
    for method in ("M05-BC","M05-RL","M05-CUR"):
        for s in SEEDS:
            blocks=sorted(r["block"] for r in rows if r["stage"]=="main" and r["method"]==method and r["seed"]==s)
            if not 2<=len(blocks)<=4 or blocks!=list(range(1,len(blocks)+1)):raise ValueError((method,s,blocks))
    return decisions


def formal_physics(frozen):
    summary={}
    for candidate in frozen:
        name=candidate["method"];seed=candidate["seed"]
        for split in ("public","heldout"):
            dest=ROOT/f"F/formal-cases/{name}/{seed}/{split}"
            if not (dest/"cases.json").exists():continue
            conditions=read(dest/"cases.json")["cases"]
            if len(conditions)!=(20 if split=="public" else 16):raise ValueError((name,seed,split,len(conditions)))
            group=summary.setdefault((name,split),dict(cases=0,success=0,substeps=0,event_reach=np.zeros(12,int),
               first_failure=Counter(),peak_settle_s=0.,terminal_station_m=[],terminal_parking_m=[],wheel_min_N=np.full(4,np.inf),
               wheel_max_N=np.zeros(4),underloaded_s=np.zeros(4),bilateral_substeps=0,robot_door_contact_substeps=0))
            for f in conditions:
                from pathlib import Path
                path=Path(f);r=read(path);ep=path.parent/"episode"
                if r["origin"]!="frame0" or r["teacher_steps"] or not r["terminated"]:raise ValueError(f)
                if r["success"] and r["ordered_event_count"]!=12:raise ValueError(f)
                group["cases"]+=1;group["success"]+=int(r["success"]);group["substeps"]+=r["physics_steps"]
                group["event_reach"]+=np.arange(1,13)<=r["ordered_event_count"]
                if not r["success"]:group["first_failure"][(r["first_failure"] or {})["reason"]]+=1
                group["peak_settle_s"]=max(group["peak_settle_s"],r.get("peak_continuous_settle_s",0.))
                group["terminal_station_m"].append(r["last"]["station_error_m"]);group["terminal_parking_m"].append(r["last"]["parking_error_m"])
                group["bilateral_substeps"]+=r["bilateral_contact_steps"];group["robot_door_contact_substeps"]+=r["robot_door_contact_steps"]
                group["wheel_min_N"]=np.minimum(group["wheel_min_N"],np.load(ep/"wheel_load_min.npy",mmap_mode="r").min(axis=0))
                group["wheel_max_N"]=np.maximum(group["wheel_max_N"],np.load(ep/"wheel_load.npy",mmap_mode="r").max(axis=0))
                group["underloaded_s"]+=np.load(ep/"wheel_unloaded_s.npy",mmap_mode="r").sum(axis=0)
    out=[]
    for (name,split),g in summary.items():
        for q in ("terminal_station_m","terminal_parking_m"):g[q+"_p95"]=float(np.quantile(g.pop(q),.95))
        out.append(dict(method=name,split=split,**g))
    return out


def build(frozen):
    rows=trainings();branches=conditional_work(rows)
    report=read(ROOT/"F/formal.json")
    if len(rows)==0:raise ValueError("Empty final training ledger")
    prefixes=read(ROOT/"D/bank/verification.json")
    touch=read(ROOT/"E/touch-complete.json");retreat=read(ROOT/"E/withdrawal/ready.json")
    probes=[read(ROOT/f"E/{s}/probes/index.json") for s in SEEDS]
    E=read(ROOT/"E/admission.json")
    student=sum(x["substeps"] for x in probes)+sum(r["substeps"] for r in touch["by_seed"])+sum(retreat["student_probe_substeps"].values())
    teacher=sum(x["teacher_recovery_substeps"] for x in probes)+touch["teacher_substeps"]+retreat["teacher_recovery_substeps"]
    direction=sum(x["direction"]["native_substeps"] for x in E["seeds"].values())
    if max(student,teacher)>245760 or direction>23040:raise ValueError(("E reference or directional quota",student,teacher,direction))
    gpu=[read(ROOT/f"F/GPU/shape{n}/calibration.json") for n in (64,256,512) if (ROOT/f"F/GPU/shape{n}/calibration.json").exists()]
    import torch
    lost_receipt=ROOT/"E/screen-recovery/original-attempt.json"
    lost_bc=read(lost_receipt)["paid_BC_unretained"] if lost_receipt.exists() else 0
    decision=ROOT/"E/screen-recovery/decision.json"
    opt_out=decision.exists() and read(decision)["choice"]=="retain_original_cap"
    screening=[torch.load(ROOT/f"E/{s}/pair/{method}/deploy.pt",map_location="cpu",weights_only=False)
               for s in SEEDS for method in ("no-WM","H8") if not (opt_out and s==1701 and method=="no-WM")]
    allowance=read(decision) if decision.exists() else {}
    screen_cost=sum(p["BC"] for p in screening)+lost_bc
    baseline_allowance=len(SEEDS)*2*256
    if screen_cost>baseline_allowance+allowance.get("extra_BC_max",0):
        raise ValueError(("E screen BC budget",screen_cost))
    screen_cases=0
    for s in SEEDS:
        for method in ("no-WM","H8"):
            if opt_out and s==1701 and method=="no-WM":continue
            d=ROOT/f"E/{s}/pair/{method}/development"
            cases=read(d/"cases.json")["cases"]
            identities=set()
            for f in cases:
                x=read(f);identities.add((x["scene"],x["side"],x["goal"]))
                if x["teacher_steps"] or x["origin"]!="frame0" or not x["terminated"]:raise ValueError(f)
            if len(identities)!=8 or len(cases)!=8:raise ValueError(("incomplete original screen suite",d))
            screen_cases+=len(cases)
    ledger=dict(chains=rows,enhancements=branches,formal_physics=formal_physics(frozen),heldout_opened=report["heldout_opened"],
        total_retained_student_decisions=sum(r["student_decisions"] for r in rows),student_substeps=sum(r["student_substeps"] for r in rows),
        separate_costs=dict(training_teacher_substeps=prefixes["teacher_substeps"],snapshot_check_new_native_substeps=prefixes["new_validation_substeps"],
            local_GPU_start_native_prefix_substeps=read(ROOT/"F/low-starts/ready.json")["paid_native_substeps"],
            E_raw_student_probe_substeps=student,E_teacher_recovery_substeps=teacher,E_direction_substeps=direction,
            E_WM_updates=sum(read(ROOT/f"E/{s}/fit.json")["WM_updates"] for s in SEEDS),E_bridge_updates=sum(read(ROOT/f"E/{s}/fit.json")["bridge_updates"] for s in SEEDS),
            E_matched_screen_BC=sum(p["BC"] for p in screening)+lost_bc,E_screen_BC_retained=sum(p["BC"] for p in screening),
            E_screen_BC_unretained=lost_bc,E_screen_cases=screen_cases,E_screen_budget_decision={k:v for k,v in allowance.items() if k!="user_authorization"},E_H8_screen_actor_updates=sum(p["model_derived_updates"] for p in screening),
            C_supervised_updates=sum(read(ROOT/f"C/{s}/ready.json")["supervised_updates"] for s in SEEDS),GPU_shape_calibration=gpu,
            GPU_backend_pair_substeps=read(ROOT/"F/backend-comparison.json")["GPU_paid_substeps"]),
        old_uncommitted_partial_physics_at_initial_D_error=None,raw_retention=read(ROOT/"F/early-retention.json")["native_missing_episodes"],
        legacy_pilot_rng_receipt=str(ROOT/"F/performance/legacy-pilot-rng.json"),
        wheel_order=["FAR","FBL","RAR","RBL"],physical_dt_s=.002,control_dt_s=.02,camera_dt_s=.1)
    if ledger["total_retained_student_decisions"]>44826624:raise ValueError("Registered training ceiling exceeded")
    write(ROOT/"F/final-ledger.json",ledger)
    return ledger
