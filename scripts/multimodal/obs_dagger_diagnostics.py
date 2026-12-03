"""Actual student/shadow disagreement and query validity, summarized on the existing training split."""
from collections import Counter
from pathlib import Path
import numpy as np
from scripts.multimodal.mm05_common import read,write

def summarize(folder,*,partial=False):
    folder=Path(folder);files=sorted(folder.glob("*/result.json"))
    if not partial and not (folder/"complete.json").exists():raise ValueError("Unsealed correction collection")
    stages={};by_start={};query_failures=Counter();per_case=[];outcome=Counter();evidence={}
    total=0;paid_substeps=0;short=0;draw_ids=set()
    for f in files:
        r=read(f);ep=f.parent/"episode"
        if r["draw"]["split"]!="train" or r["origin"]!="frame0" or r["teacher_steps"]!=0:raise ValueError("Mixed DAgger source")
        get=lambda k:np.load(ep/(k+".npy"),mmap_mode="r")
        ph=get("judge_phase");t=get("substeps");v=get("high9_valid");low=get("shadow_low16_valid");execute=get("actual_executor_feasible")
        req=get("high9_applied");expert=get("expert9");fail_step=r.get("first_shadow_failure_step")
        if not np.all((t>=1)&(t<=10)) or np.any(get("execution_source")!=0):raise ValueError("Invalid physical or teacher action source")
        if int(t.sum())!=r["paid_substeps"] or len(t)!=r["paid_decisions"]:raise ValueError("Native raw array and case payment differ")
        draw_id=(r["draw"]["split"],r["draw"]["draw_index"])
        if draw_id in draw_ids:raise ValueError("Repeated DAgger physical draw")
        draw_ids.add(draw_id);paid_substeps+=int(t.sum());short+=int(np.count_nonzero(t<10))
        postfail=(np.cumsum(t)-t)>=fail_step if fail_step is not None else np.zeros(len(t),bool)
        reasons=get("invalid_reason")
        for i in np.unique(ph):
            sl=(ph==i);valid=sl&v;err=np.abs(req[valid]-expert[valid]);k=str(int(i))
            row=stages.setdefault(k,dict(queries=0,high9_valid=0,shadow_low16_outside=0,actual_executor_infeasible=0,
                shadow_already_failed=0,abs_action_error_sum=np.zeros(9,float)))
            row["queries"]+=int(sl.sum());row["high9_valid"]+=int(valid.sum())
            row["shadow_low16_outside"]+=int(np.sum(sl&~low));row["actual_executor_infeasible"]+=int(np.sum(sl&~execute))
            row["shadow_already_failed"]+=int((postfail&sl).sum());row["abs_action_error_sum"]+=err.sum(0)
            query_failures.update(map(str,reasons[sl&~v]))
        p=r["draw"]["perturbation"];bin_id=min(2,int(3*max(abs(p["dx"])/.04,abs(p["dy"])/.04,abs(p["yaw"])/4)))
        key=f"{r['side']}-{r['goal']}/offset-{bin_id}";n,s=by_start.get(key,[0,0]);by_start[key]=[n+1,s+int(r["ordered_event_count"]>=2)]
        outcome[str(r["ordered_event_count"])]+=1;total+=len(ph)
        k=(r["first_failure"] or {}).get("reason","success" if r["success"] else "budget-truncated")
        evidence.setdefault(k,str(f));per_case.append(dict(id=r["id"],queries=len(ph),first_shadow_failure_step=fail_step,
              original_first_failure=k,paid_substeps=r["paid_substeps"],events=r["ordered_event_count"]))
    for row in stages.values():
        value=row.pop("abs_action_error_sum")
        row["valid_fraction"]=row["high9_valid"]/row["queries"]
        row["mean_abs_high9_error"]=list(value/row["high9_valid"]) if row["high9_valid"] else None
    out=dict(sealed=not partial,origin="frame0 under exact frozen learned high and original analytic low, zero interventions",
        attempts=len(files),decisions=total,actual_native_substeps=paid_substeps,short_intervals=short,unique_train_draws=len(draw_ids),raw_source_all_student=True,by_judge_phase=stages,explicit_invalid_reasons=query_failures,
        pose_task_counts_then_settle=by_start,event_count_histogram=outcome,representative_failures=evidence,cases=per_case)
    write(folder/("partial-query-diagnostics.json" if partial else "query-diagnostics.json"),out)
    return out

