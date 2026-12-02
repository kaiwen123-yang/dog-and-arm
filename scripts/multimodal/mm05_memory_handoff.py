"""Use the remaining C confirmation budget if the trained full-task low changes at A1."""
from scripts.multimodal.mm05_common import *
from scripts.multimodal.mm05_cases import evaluate,conditions,score


def run():
    source=read(ROOT/"C/admission.json");a0=read(ROOT/"A/A0-initial-parent.json");a1=read(ROOT/"A/A1-main-low.json")
    if not source["admitted"] or a0["selected"]==a1["selected"]:
        write(ROOT/"C/handoff.json",dict(admitted=source["admitted"],additional_cases=0,reason="A0 screening closed or identical A1 actuation",identity=a1["selected"]))
        return
    first_count=sum(1 for _ in (ROOT/"C").glob("*/memory/confirm/[0-9][0-9][0-9]/result.json"))
    if first_count+24>36:raise ValueError("C handoff exceeds its independent confirmation budget")
    per={};paid=0;repeats=0
    for seed in SEEDS:
        scorecard={};rows={}
        for k in ("base","memory"):
            loc=ROOT/f"C/{seed}/{k}/A1";policy=loc/"package.json"
            write(policy,dict(identity=a1["selected"][str(seed)],adapter=str(ROOT/f"C/{seed}/{k}/full.pt")))
            rows[k]=evaluate(policy,loc/"nominal",conditions(["tr_nominal"]),"dev","C-"+k,3,"all")
            scorecard[k]=score(rows[k]);paid+=len(rows[k])
        b,m=scorecard["base"],scorecard["memory"]
        ok=source["seeds"][str(seed)]["qualified"] and m["success"]>=b["success"] and m["ordered_events"]>=b["ordered_events"] and (
            m["ordered_events"]>b["ordered_events"] or m["p95_station_m"]<=.8*b["p95_station_m"])
        if ok and first_count+24+repeats+1<=36:
            idx=max(range(4),key=lambda i:rows["memory"][i]["ordered_event_count"]-rows["base"][i]["ordered_event_count"])
            loc=ROOT/f"C/{seed}/memory/A1"
            rep=evaluate(loc/"package.json",loc/"repeat",[conditions(["tr_nominal"])[idx]],"reload","C-memory",1)[0];paid+=1;repeats+=1
            ok=rows["memory"][idx]["events"]==rep["events"] and rows["memory"][idx]["physics_steps"]==rep["physics_steps"]
        per[str(seed)]=dict(qualified=ok,comparison=scorecard)
    write(ROOT/"C/handoff.json",dict(admitted=sum(v["qualified"] for v in per.values())>=2,additional_cases=paid,prior_cases=first_count,seeds=per))
if __name__=="__main__":run()
