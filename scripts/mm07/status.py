import json
from scripts.mm07.common import ROOT,now,read
from scripts.mm07.budget import report
def go():
    q=read(ROOT/"F/queue.json") if (ROOT/"F/queue.json").is_file() else {}
    b=report()["roles"];p=read(ROOT/"F/published.json") if (ROOT/"F/published.json").is_file() else None
    learners={}
    for f in [*(ROOT/"L2").glob("*/*/progress.json"),*(ROOT/"L3").glob("E?/progress.json")]:
        j=read(f);d=f.with_name("durable.json")
        learners[str(f.parent.relative_to(ROOT))]=[j["updates"],read(d)["update"] if d.exists() else 0]
    print(json.dumps(dict(run=read(ROOT/"identity.json")["run_id"],at=now(),queue=q,learners_current_and_durable=learners,
          physics_decisions_exact=sum(v["exact"] for v in b.values() if v["kind"]!="updates"),solved_substeps=sum(v["substeps"] for v in b.values()),
          outstanding_decisions=sum(v["reserved"] for v in b.values() if v["kind"]!="updates"),
          paid_unknown_upper_bound={k:v["unknown_upper"] for k,v in b.items() if v["unknown_upper"]},
          cases=len(list((ROOT/"runs").rglob("spec.json"))),publication=p,real_motion_commands=0),ensure_ascii=False,indent=2))
if __name__=="__main__":go()
