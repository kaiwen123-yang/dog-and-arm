"""One-shot perception confirmation. No exposure to a held-out draw before the development threshold."""
from scripts.mm08.runtime import *
from scripts.mm08.io8 import *
import numpy as np
V=R/"L5/E0-wide-v1"
A=R/"advance"
def qualifies(v):
    error=v.get("near_p95_xy_mm_yaw_deg_handle_mm")
    return bool(v.get("episodes",0)>=64 and v.get("near_episodes",0)==v["episodes"] and error and np.isfinite(error).all()
                and error[0]<=REG["gates"]["G5"]["p95_xy_mm"] and error[1]<=REG["gates"]["G5"]["p95_yaw_deg"])
def measure(scope,i,parent,closed):
    from scripts.mm08.physical import World,split
    from scripts.mm07.sensors import Navigation
    import torch
    torch.set_num_threads(1)
    draw=split(scope)[i]
    ident=f"estimated-{parent.stem}-{i:03}" if closed else f"sensor-check-{i:03}"
    out=R/"cases"/ident
    assert read(A/"seals/g5-once.json")["sha"]==sha(parent)
    if (out/"result.json").is_file():
        row=read(out/"result.json");assert row["actor_sha"]==sha(parent) and row["draw"]==draw["id"]
        return row
    role="G5" if closed else "confirmation_final"
    w=World(R,draw);nav=None
    try:
        o=w.observe();nav=Navigation(w,dict(controller="engineering-sensors" if closed else "visual",vision=str(parent)))
        reserve(ident,role,2852);paid=0;partial=0;errors=[]
        try:
            while not o["done"] and w.j.i<(2 if closed else 3):
                if closed:cmd=nav.action(o)
                else:
                    pred=nav.estimate(o);cmd=o["expert"].copy()
                    if o["image"] is not None and np.linalg.norm(o["oracle"][:2])<=.05:
                        y=o["oracle"];ang=np.arctan2(pred[2],pred[3])-np.arctan2(y[2],y[3])
                        errors.append([1000*np.linalg.norm(pred[:2]-y[:2]),abs(np.degrees(np.arctan2(np.sin(ang),np.cos(ang)))),1000*np.linalg.norm(pred[4:7]-y[6:9])])
                if paid>=2852:raise ValueError("bound exceeded")
                partial=1;o=w.step(cmd,source="student" if closed else "teacher");partial=0;paid+=1
                if paid%64==0:write(out/"progress.json",identity()|dict(steps=w.j.steps,decisions=paid))
            row=dict(id=ident,actor_sha=sha(parent),split=scope,draw=draw["id"],mode="G5_estimated" if closed else "G5_measure",
                     task=draw["side"]+str(draw["goal"]),at=now(),events=w.j.i,added=w.j.i,inherited=0,terminal=bool(o["done"]),success=False,
                     full_from_start=False,new_grip=False,first_failure=w.j.failure,paid=paid,substeps=w.j.steps,role=role,physical_commands=0,
                     near=errors,rejected=not closed and not errors)
            write(out/"result.json",row)
        except BaseException:
            settle(ident,paid,min(paid*10,w.j.steps),"fault",partial);raise
        settle(ident,paid,w.j.steps,"complete");return row
    finally:w.close()
def main():
    path=A/"seals/g5-once.json"
    while not path.exists():
        if (R/"STOP").exists():return
        candidates=sorted(V.glob("dev-u*.json"),key=lambda p:int(p.stem[5:]))
        for p in candidates:
            metrics=read(p)
            if not qualifies(metrics):continue
            ck=V/(p.stem[4:]+".pt")
            assert sha(ck)==metrics["sha"]
            seal(path,dict(sha=metrics["sha"],file=ck.name,dev=sha(p),confirm=sha(R/"splits/perception_confirm.json")))
            break
        if path.exists():break
        finished=read(V/"worker.json").get("state")=="complete"
        write(A/"sensor-gate.json",dict(at=now(),state="dev not qualified" if finished else "waiting for dev threshold",checked=len(candidates)))
        if finished:return
        time.sleep(45)
    from scripts.mm08.sequence import release
    release("confirmation_final")
    m=read(path);parent=V/m["file"];dev=read(V/("dev-"+parent.stem+".json"))
    assert m["confirm"]==sha(R/"splits/perception_confirm.json")==read(R/"splits/lock.json")["panels"]["perception_confirm"]["sha"]
    rows=[]
    for i in range(64):
        if (R/"STOP").exists():return
        rows.append(measure("perception_confirm",i,parent,False))
        write(A/"sensor-gate.json",dict(at=now(),state="confirmation",finished=len(rows)))
    errors=[v for x in rows for v in x["near"]]
    confirm=dict(episodes=len(rows),near_episodes=sum(not x["rejected"] for x in rows),near_p95_xy_mm_yaw_deg_handle_mm=np.quantile(errors,.95,axis=0).tolist() if errors else None)
    if not qualifies(confirm):
        write(A/"sensor-gate.json",dict(at=now(),state="independent confirmation failed",results=confirm));return
    seal(A/"release/G5.json",dict(passed=True,model=m["sha"],confirmation=confirm,dev_hash=m["dev"]));release("G5")
    results=[]
    for i in range(256,384):
        if (R/"STOP").exists():return
        results.append(measure("dev",i,parent,True))
        write(A/"sensor-gate.json",dict(at=now(),state="estimated navigation",finished=len(results)))
    n=sum(x["events"]>=2 for x in results)
    write(A/"sensor-gate.json",dict(at=now(),state="complete",settle=n,n=len(results),candidate=n>=116,model=m["sha"]))
if __name__=="__main__":
    with mutex(A/"sensor-gate.lock",False):main()
