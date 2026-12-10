"""MM08 G2+ coordinator. One immutable panel per model/split, no selection on confirmation."""
from scripts.mm08.formal import *
from scripts.mm08.panel import execute,init
from scripts.mm08.follow import qualifies
from concurrent.futures import ProcessPoolExecutor,as_completed
from collections import defaultdict,Counter
import multiprocessing as mp
import traceback
def capacity(n):
    p=R/"queue/limits.json"
    if p.is_file() and read(p).get("owner")!="MM08-advance":raise RuntimeError("foreign resource setting")
    write(p,dict(max_workers=n,owner="MM08-advance",reason="retain at most 22 CPU slots across formal and capture workers",at=now()))
def release(role):
    gate()
    if role in ("G3","G4","G5","visual_39_of_128"):
        assert read(A/"release"/(role+".json"))["passed"]
    lim=REG["native_decisions"]
    amount=lim["reserve_confirmation_final_only"] if role=="confirmation_final" else lim["incremental"][role]
    def add(b):
        b["roles"].setdefault(role,dict(cap=amount,paid=0,steps=0,uncertain=0))
        assert b["roles"][role]["cap"]==amount
        assert sum(v["cap"] for k,v in b["roles"].items() if k!="warp")<=lim["max_total"]
    modify(add)
def policy(f,s,u):
    p=folder(f,s)/f"u{u}.pt";m=read(p.with_suffix(".json"))
    return dict(family=f,seed=s,rung=u,model=str(p),actor_sha=m["sha256"])
def job(model,stage,i,role,scope="dev",entrance=None,**kw):
    kw.update(model)
    tag=stage+"-"+scope+"-"+model["family"]+"-"+str(model["seed"])+"-u"+str(model["rung"])+"-"+model["actor_sha"][:12]
    a=dict(name=f"{tag}-{i:04}",panel=stage,role=role,split=scope,i=i,**kw)
    if entrance is not None:
        p=R/"cases"/entrance/"settled.pkl.zst"
        a.update(entrance=entrance,snapshot_sha=sha(p))
    return a
def reserve_panel(name,jobs):
    assert jobs and len({v["name"] for v in jobs})==len(jobs)
    assert len({v["split"] for v in jobs})==1 and len({v["panel"] for v in jobs})==1
    for j in jobs:j["authorization"]=name
    seal(A/"seals"/(name+".json"),dict(split=jobs[0]["split"],panel=jobs[0]["panel"],job_hashes=[key(j) for j in jobs],
        policies=sorted(set(j.get("actor_sha","teacher") for j in jobs)),draw_indices=sorted(set(j["i"] for j in jobs))))
def start_worker():
    k=mp.current_process()._identity[-1]
    init(16+(k-1)%6)
def run_list(name,jobs):
    assert len({j["name"] for j in jobs})==len(jobs)
    seal(A/"panels"/(name+".json"),jobs)
    todo=[];results={}
    for j in jobs:
        p=R/"cases"/j["name"]
        if (p/"result.json").exists():
            assert key(read(p/"spec.json"))==key(j)
            results[j["name"]]=read(p/"result.json")
        else:todo.append(j)
    def status():
        write(A/"eval-status.json",dict(at=now(),name=name,n=len(jobs),finished=len(results),new_grip=sum(v["new_grip"] for v in results.values()),full=sum(v["full_from_start"] for v in results.values()),paid=sum(v["paid"] for v in results.values())))
    status()
    if todo:
        capacity(16)
        while True:
            q=read(R/"queue/live.json")
            if any(x["cpu"]>=16 and live(x) for x in q["running"].values() if "born" in x) or not admit(memory(),6*G)[0]:
                if (R/"STOP").exists():raise InterruptedError()
                time.sleep(3);continue
            break
        with ProcessPoolExecutor(max_workers=6,initializer=start_worker,mp_context=mp.get_context("fork")) as pool:
            for z in range(0,len(todo),24):
                if (R/"STOP").exists():raise InterruptedError()
                futures=[pool.submit(execute,v) for v in todo[z:z+24]]
                for result in as_completed(futures):
                    row=result.result();results[row["id"]]=row;status()
    rows=[results[j["name"]] for j in jobs]
    write(A/"panels"/(name+".result.json"),dict(n=len(rows),paid=sum(x["paid"] for x in rows),grip=sum(x["new_grip"] for x in rows),full=sum(x["full_from_start"] for x in rows),events=Counter(x["events"] for x in rows),failures=Counter(str((x["first_failure"] or {}).get("reason")) for x in rows)))
    return rows
def score(rows):
    return dict(n=len(rows),grip=sum(v["new_grip"] for v in rows),reach=sum(v["events"]>=3 for v in rows),
        full=sum(v["full_from_start"] for v in rows),settle=sum(v["events"]>=2 for v in rows),
        per_task={t:sum(v["task"]==t and v["new_grip"] for v in rows) for t in TASKS},
        peak=max((v["peak_force_N"] for v in rows),default=0.),progress=sum(v["nearest_tcp_m"]<.02 for v in rows))
def panel(models,stage,n,role,scope="dev",offset=0,permit=None):
    jobs=[]
    for i in range(n):
        for m in models:
            entrance=None
            if stage=="G3":entrance=f"g3dev-{i:03}" if scope=="dev" else f"confirm-start-{i+offset:03}"
            jobs.append(job(m,stage,i+offset,role,scope,entrance))
    if permit:reserve_panel(permit,jobs)
    tag=stage+"-"+scope+"-"+str(n)+"-"+key(jobs)[:16]
    rows=run_list(tag,jobs);by=defaultdict(list)
    for row in rows:by[row["actor_sha"]].append(row)
    scored={m["actor_sha"]:score(by[m["actor_sha"]]) for m in models}
    write(A/"scores"/(tag+".json"),dict(models=models,metrics=scored))
    return by
def screen(rung,models):
    # First 32 are literally part of the 128 panel; completed case IDs are reused.
    rows=panel(models,"G3",32,"G2",offset=128)
    print(now(),"screen",rung,[(m["family"],m["seed"],score(rows[m["actor_sha"]])["grip"]) for m in models],flush=True)
    return rows
def main():
    gate();release("G2");release("confirmation_final");recover()
    assert sha(R/"splits/dev.json")==read(R/"splits/lock.json")["panels"]["dev"]["sha"]
    while not all((R/f"cases/g3dev-{i:03}/result.json").exists() for i in range(32)):
        if (R/"STOP").exists():return
        time.sleep(5)
    models=[policy(f,s,4096) for f in FAMILIES for s in SEEDS]
    screen(4096,models)
    capacity(22)
if __name__=="__main__":
    with mutex(A/"eval.lock",False):main()
