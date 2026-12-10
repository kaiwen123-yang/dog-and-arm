"""Deterministic promotion. No manual stage flip, no wall-clock budget, no held-out tuning."""
from scripts.mm08.sequence import *
from scripts.mm08.downstream import residual_experiment,entry_jobs
from scripts.mm08.distill import distill
import subprocess
def record(state,**more):
    v=dict(at=now(),state=state,**more)
    write(A/"pipeline.json",v);append(A/"history.jsonl",v);print(v,flush=True)
def plateau(series):
    if len(series)<3:return False
    a=series[-3:]
    if len({v["cohort"] for v in a})!=1 or any(v["n"]!=128 for v in a):return False
    return all(y["grip"]-x["grip"]<2 and y["reach"]-x["reach"]<4 and y["progress"]-x["progress"]<4 for x,y in zip(a,a[1:]))
def advance(role,models):
    if role in ("G3","G4"):
        assert len({v["seed"] for v in models})>=2 and len({v["family"] for v in models})==1
    record0=dict(passed=True,policies=[v["actor_sha"] for v in models],family=models[0]["family"],models=models)
    seal(A/"release"/(role+".json"),record0);release(role)
    record("released",gate=role,policies=record0["policies"])
def confirmed(models,stage):
    assert stage in ("G3","G4")
    f=models[0]["family"];slot=FAMILIES.index(f)
    index=slot*128+(384 if stage=="G4" else 0)
    locked=A/"selection"/(stage+"-"+f+".json")
    seal(locked,dict(stage=stage,models=models,split="confirmation",start=index,n=128))
    if stage=="G3":
        j=entry_jobs("entrance","confirmation_final","confirmation",index,128,"confirm-start")
        reserve_panel("entries-"+stage+f,j)
        entries=run_list("entries-"+stage+f,j)
        if not all(r["events"]==2 and r["inherited"]==0 for r in entries):
            record("incomplete independent entrance panel",gate=stage,family=f)
            return []
    by=panel(models,stage,128,"confirmation_final","confirmation",index,stage+"-"+f)
    return [m for m in models if qualifies(by[m["actor_sha"]],stage)]
def downstream(g3):
    # Only one accepted family is frozen. Confirmation is locked and never used to rank candidates.
    release("G3")
    parent=g3[0]
    record("G3 parent / zero / trained residual",parent=parent["actor_sha"])
    residual_experiment(parent)
    by=panel(g3,"G4",128,"G3")
    selected=[m for m in g3 if qualifies(by[m["actor_sha"]],"G4")]
    if len(selected)<2:
        record("G4 not qualified on development",eligible=len(selected));return
    passed=confirmed(selected,"G4")
    if len(passed)<2:
        record("G4 independent panel not qualified",eligible=len(passed));return
    advance("G4",passed)
    # Reload the exact frozen identities for the one-time test. No test feedback to training.
    tests=panel(passed,"frozen-final",100,"confirmation_final","final",0,"final-"+passed[0]["family"])
    write(A/"frozen-results.json",{k:score(v) for k,v in tests.items()})
    capacity(19)
    student=distill(passed[0])
    visual=run_list("visual-dev-"+student["actor_sha"][:12],[job(student,"visual-dev",i,"G4","dev") for i in range(128)])
    if len(visual)==128 and len({x["draw"] for x in visual})==128 and sum(x["full_from_start"] for x in visual)>=39:
        advance("visual_39_of_128",[student]);residual_experiment(student,visual=True)
    else:record("visual gate withheld",full=sum(x["full_from_start"] for x in visual),n=len(visual))
def train_next(active,rung):
    capacity(19)
    while not (DATA/"lock-256.json").is_file():
        if (R/"STOP").exists():raise InterruptedError()
        q=read(R/"queue/live.json")
        if any(k.startswith("newlabels-") for k in q["faults"]):raise RuntimeError("label worker failed")
        if not live(q) and not (DATA/"lock-256.json").is_file():raise RuntimeError("missing labels after dispatcher exit")
        time.sleep(12)
    for seed in SEEDS:
        choose=[f for f in FAMILIES if (f,seed) in active and not (folder(f,seed)/f"u{rung}.json").is_file()]
        if not choose:continue
        while not admit(memory(),5*G)[0] or gpu()["free_MiB"]<12000:
            if (R/"STOP").exists():raise InterruptedError()
            time.sleep(10)
        record("training",seed=seed,families=choose,rung=rung)
        children=[subprocess.Popen(["taskset","-c",str(19+j),sys.executable,"-u","-m","scripts.mm08.formal","fit",f,str(seed),str(rung)]) for j,f in enumerate(choose)]
        write(A/"train-status.json",dict(state="training",at=now(),rung=rung,seed=seed,pids=[v.pid for v in children],families=choose))
        rc=[p.wait() for p in children]
        if (R/"STOP").exists():raise InterruptedError()
        if any(rc):raise RuntimeError(("optimizer exit",rc))
    write(A/"train-status.json",dict(state="rung-complete",rung=rung,at=now()))
def workflow():
    gate();release("G2");release("confirmation_final");recover()
    if (A/"release/G3.json").exists():
        downstream(read(A/"release/G3.json")["models"]);return
    active=[(f,s) for f in FAMILIES for s in SEEDS]
    histories=defaultdict(list);blocked=set()
    for u in RUNGS:
        if not active:break
        if u>4096:
            record("waiting for 256 qualified training trajectories",rung=u)
            capacity(22)
            while not (DATA/"lock-256.json").is_file():
                if (R/"STOP").exists():raise InterruptedError()
                if not live(read(R/"queue/live.json")) and len(list(R.glob("cases/newlabels-*/result.json")))<256:raise RuntimeError("incomplete training sources")
                time.sleep(10)
            with mutex(A/"train.lock",False):train_next(active,u)
        models=[policy(f,s,u) for f,s in active]
        record("independent dev screen",rung=u,models=len(models))
        first=screen(u,models)
        # At most 96 further successes. A screen never substitutes for a complete plateau panel.
        full=[m for m in models if u>4096 or score(first[m["actor_sha"]])["grip"]>=7]
        if not full:continue
        while not all((R/f"cases/g3dev-{i:03}/settled.pkl.zst").exists() for i in range(128)):
            if (R/"STOP").exists():raise InterruptedError()
            if all((R/f"cases/g3dev-{i:03}/result.json").exists() for i in range(128)):raise ValueError("incomplete teacher settle coverage")
            time.sleep(8)
        record("matched 128 development",rung=u,models=len(full))
        by=panel(full,"G3",128,"G2",offset=128)
        eligible=defaultdict(list)
        for m in full:
            f,s=m["family"],m["seed"];g=by[m["actor_sha"]]
            data=read(folder(f,s)/f"u{u}.json")["data"]
            vals=score(g)|dict(cohort=data,rung=u)
            histories[f,s].append(vals);write(A/"history"/f"{f}-{s}.json",histories[f,s])
            if qualifies(g,"G3"):eligible[f].append(m)
        for f,candidates in eligible.items():
            if len(candidates)<2 or f in blocked:continue
            approved=confirmed(candidates,"G3")
            if len(approved)>=2:
                advance("G3",approved);downstream(approved);return
            blocked.add(f);record("independent gate failed, family sealed",family=f)
        retained=[]
        for f,s in active:
            if f in blocked or plateau(histories[f,s]):
                record("stop branch",family=f,seed=s,reason="sealed confirmation" if f in blocked else "matched plateau",rung=u)
            else:retained.append((f,s))
        active=retained
    record("Oracle branch complete, no G3",unopened=["local residual","G4","visual residual","world model"])
if __name__=="__main__":
    with mutex(A/"eval.lock",False),mutex(A/"pipeline.lock",False):
        try:
            workflow();record("complete",g3=(A/"release/G3.json").exists(),g4=(A/"release/G4.json").exists())
        except (OverflowError,InterruptedError) as e:record("budget or explicit stop",detail=str(e))
        except BaseException as e:
            record("confirmed fault",reason=repr(e));raise
        finally:capacity(22)
