"""Development-only model selection, finite conditional continuations and joint closure."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
from statistics import median

from scripts.multimodal.mm03_b import TASKS, freeze_file
from scripts.multimodal.mm04_budget import reserve_confirmation
from scripts.multimodal.mm04_final import Policy, SEEDS, ensure_pure, hash_file, load, locked

METHODS = ("M-BC", "M-RL", "M-RL-WM")
SCENES = ("tr_nominal", "va_pose")
KEY_EVENTS = {"approach_base":1,"settle":2,"grasp":4}


def directory(root, method, block=None):
    path = root / "D/review" / method
    return path / f"block{block}" if block else path


def summarize(replicates):
    cases = {}
    expected = {(scene, side, goal) for scene, (side, goal) in itertools.product(SCENES, TASKS)}
    for rows in replicates:
        keys = {(x["scene"], x["side"], x["goal"]) for x in rows}
        if keys != expected or len(rows) != len(expected):
            raise ValueError("Development sample is not the registered eight-case cohort")
        for x in rows:
            ensure_pure(x)
            key = f"{x['scene']}/{x['side']}{x['goal']}"
            cases.setdefault(key, []).append((len(x["events"]), bool(x["success"])))
    n = len(replicates)
    if n not in (1,3):
        raise ValueError("Expected one screen or three independent repeats")
    case_medians = {k:median(x[0] for x in v) for k,v in cases.items()}
    tasks = {f"{side}{goal}":median(x[0] for scene in SCENES for x in cases[f"{scene}/{side}{goal}"])
             for side,goal in TASKS}
    retained = sorted(f"{k}/{name}" for k,v in cases.items() for name,idx in KEY_EVENTS.items()
                      if sum(x[0]>=idx for x in v)*3>=2*n)
    full = sorted(k for k,v in cases.items() if sum(x[1] for x in v)*3>=2*n)
    return dict(repeats=n, cases=case_medians, tasks=tasks, key_events=retained, full=full,
                sum_events=sum(case_medians.values()))


def compare(prior, current):
    if prior is None:
        return dict(retained=True, new_full=current["full"], improved_tasks=[], stage=False)
    kept=set(prior["full"]) <= set(current["full"])
    key_retention=set(prior["key_events"]) <= set(current["key_events"])
    gains=sorted(k for k,v in current["tasks"].items() if v>=prior["tasks"][k]+1)
    stage=kept and key_retention and len(gains)>=2 and current["sum_events"]>prior["sum_events"]
    return dict(retained=kept, new_full=sorted(set(current["full"])-set(prior["full"])) if kept else [],
                improved_tasks=gains, stage=stage)


def prior_state(root, method, block):
    return load(directory(root,method,block-1)/"review.json") if block>1 else {
        "best":{},"next_seeds":list(SEEDS),"no_progress_blocks":0,"unspent":[],"consumed":[],
        "ever_confirmed_full":{}}


def screen(root, method, block):
    prev=prior_state(root,method,block)
    result={}
    for seed in prev["next_seeds"]:
        path=root/f"D/main/{method}/seed{seed}/block{block}"
        actual=load(path/"actual.json")
        if actual["state"]!="completed":
            raise RuntimeError(f"Unfinished training block: {path}")
        ck=path/"latest.pt"
        score=summarize([load(path/"development.json")])
        key=str(seed)
        old=prev["best"].get(key)
        delta=compare(old["score"] if old else None,score)
        # Single-run dev scores only nominate a bounded independent check.
        proposal=old is None or (not old["confirmed"] and score["sum_events"]>=old["score"]["sum_events"])
        proposal=proposal or bool(delta["new_full"]) or delta["stage"]
        result[key]=dict(block=block, candidate=dict(implementation="residual",method=method,seed=seed,
            checkpoint=str(ck),sha256=hash_file(ck)),screen=score,request_reload=proposal)
    freeze_file(directory(root,method,block)/"screen.json",result)


def confirm_scene(payload):
    root,folder,candidate,seed,repeat,scenes=payload
    policy=Policy(root,candidate)
    try:
        return [policy.evaluate(folder/f"confirm{seed}",f"reload{repeat}",scene,side,goal)
                for scene in scenes for side,goal in TASKS]
    finally:
        policy.close()


def confirm(root,method,block,seed):
    folder=directory(root,method,block)
    row=load(folder/"screen.json")[str(seed)]
    prefix=f"D-{method}-{seed}-block{block}"
    granted=row["request_reload"] and reserve_confirmation(root,prefix,24)
    if not granted:
        reason="screen did not improve the recorded best" if not row["request_reload"] else "shared confirmation allocation exhausted"
        freeze_file(folder/f"confirm{seed}.json",dict(confirmed=False,reason=reason,physics_steps=0,episodes=0))
        return
    import os
    workers=int(os.environ.get("MM04_CONFIRM_WORKERS","1"))
    if not 1<=workers<=6:raise ValueError(workers)
    # Each independent condition is reloaded three times. The shared allocation,
    # case directories, candidate identity and reduction order are unchanged.
    shards=[SCENES] if workers<=3 else [(scene,) for scene in SCENES]
    chunks=[(root,folder,row["candidate"],seed,rep,scenes) for rep in range(3) for scenes in shards]
    if workers==1:
        blocks=list(map(confirm_scene,chunks))
    else:
        import multiprocessing
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(workers,mp_context=multiprocessing.get_context("spawn")) as pool:
            blocks=list(pool.map(confirm_scene,chunks,chunksize=1))
    reps=blocks if len(shards)==1 else [blocks[i]+blocks[i+1] for i in (0,2,4)]
    score=summarize(reps)
    freeze_file(folder/f"confirm{seed}.json",dict(confirmed=True,episodes=24,score=score,rows=reps,
        physics_steps=sum(c["physics_steps"] for rep in reps for c in rep)))


def agreement(deltas):
    directions={s:set(v["improved_tasks"]) for s,v in deltas.items() if v["stage"]}
    stages = any(len(a & b)>=2 for a,b in itertools.combinations(directions.values(),2))
    completions = [{c.split("/",1)[1] for c in v["new_full"]} for v in deltas.values()]
    return stages or any(a & b for a,b in itertools.combinations(completions,2))


def progress_token(method, block, eligible, reason, evidence):
    raw=json.dumps([method,block,eligible,reason,evidence],sort_keys=True,separators=(",",":")).encode()
    return dict(progress_id=hashlib.sha256(raw).hexdigest(),seeds=eligible,reason=reason,block=block)


def close_recipe(root, method, block, record, reason):
    freeze_file(directory(root,method)/"closed.json",dict(closed=True,block=block,reason=reason,
         best=record["best"],review=str(directory(root,method,block)/"review.json")))


def review(root,method,block):
    prev=prior_state(root,method,block)
    folder=directory(root,method,block)
    screens=load(folder/"screen.json")
    best=dict(prev["best"]); changes={}; refreshed=[]; first_new=[]
    history={k:list(v) for k,v in prev["ever_confirmed_full"].items()}
    for s in prev["next_seeds"]:
        key=str(s); row=screens[key]; conf=load(folder/f"confirm{s}.json"); old=best.get(key)
        score=conf.get("score",row["screen"])
        old_score=old["score"] if old is not None and old["confirmed"] else None
        change=compare(old_score,score)
        # Without a comparison baseline stage gains cannot earn extensions.
        if old_score is None: change["stage"]=False
        if not conf["confirmed"]:
            changes[key]=dict(new_full=[],improved_tasks=[],stage=False)
            if old is None or (not old["confirmed"] and (len(score["full"]),score["sum_events"])>
                               (len(old["score"]["full"]),old["score"]["sum_events"])):
                best[key]=dict(candidate=row["candidate"],score=score,confirmed=False,block=block)
            continue
        newly_seen=sorted(set(change["new_full"]) - set(history.get(key,[])))
        if newly_seen and not history.get(key): first_new.append(s)
        history[key]=sorted(set(history.get(key,[]))|set(score["full"]))
        if old_score is None or change["new_full"] or change["stage"]:
            best[key]=dict(candidate=row["candidate"],score=score,confirmed=True,block=block)
            if old_score is not None or newly_seen:refreshed.append(s)
        changes[key]=change
    queue=list(prev["unspent"]); consumed=list(prev["consumed"])
    eligible=list(prev["next_seeds"])
    if agreement(changes):
        queue.append(progress_token(method,block,eligible,"two seeds retained prior successes and confirmed matched progress",changes))
    elif first_new:
        queue.append(progress_token(method,block,first_new,"first independently confirmed complete task",changes))
    stale=0 if refreshed or block==1 else prev["no_progress_blocks"]+1
    next_seeds=[]; use=None;reason="within registered initial blocks"
    if block==8:reason="maximum eight blocks"
    elif stale>=2:reason="two complete blocks without a confirmed historical record"
    else:
        if block<4:next_seeds=eligible
        else:
            for t in queue:
                allowed=sorted(set(eligible)&set(t["seeds"]))
                if allowed and t["progress_id"] not in consumed:
                    next_seeds=allowed;use=t["progress_id"];consumed.append(use)
                    break
            reason="conditional extension" if next_seeds else "no unused confirmed progress"
    if method=="M-RL-WM" and (root/"E/closed-main-model.json").exists():
        model_close=load(root/"E/closed-main-model.json")
        if int(model_close["block"])<=block:
            next_seeds=[];reason="world-model physical comparison closed"
    state=dict(method=method,block=block,best=best,changes=changes,new_confirmed_records=refreshed,
        ever_confirmed_full=history,no_progress_blocks=stale,next_seeds=next_seeds,
        unspent=[t for t in queue if t["progress_id"] not in consumed],consumed=consumed,consumed_this_block=use,
        reason=reason)
    if next_seeds:
        for s in next_seeds:
            freeze_file(root/f"F/extensions/D/{method}/seed{s}/block{block+1}.json",
                dict(seed=s,method=method,block=block+1,source=str(folder/"review.json"),progress_id=use,reason=reason))
    else:close_recipe(root,method,block,state,reason)
    freeze_file(folder/"review.json",state)


def close_wm(root):
    ec=load(root/"E/closed-main-model.json")
    block=int(ec["block"])
    state=load(directory(root,"M-RL-WM",block)/"review.json")
    close_recipe(root,"M-RL-WM",block,state,"world-model physical comparison closed")


def seal_dependencies(root):
    e=root/"E/admission.json"
    methods=METHODS if e.exists() and load(e)["admitted"] else METHODS[:2]
    sources=[e,root/"A/legacy-lock.json",root/"A/repeatability.json"]
    sources += [root/f"D/r59/r59/seed{s}/block0/actual.json" for s in SEEDS]
    sources += [root/f"B/review/{m}/closed.json" for m in ("L-BC","L-PPO")]
    sources += [root/f"C/{v}/seed{s}/development.json" for v,s in itertools.product(("belief","window","oracle"),SEEDS)]
    sources += [directory(root,m)/"closed.json" for m in methods]
    return methods,sources


def seal(root):
    methods,sources=seal_dependencies(root)
    for path in sources:
        data=load(path)
        if path.name=="closed.json" and data["closed"] is not True:raise ValueError(f"Branch still open: {path}")
    candidates=[]
    for m in methods:
        model=load(directory(root,m)/"closed.json")["best"]
        if set(model)!=set(map(str,SEEDS)):raise ValueError(f"Incomplete candidate cohort for {m}")
        for s in SEEDS:
            item=model[str(s)]; c=item["candidate"]
            if c["method"]!=m or c["seed"]!=s or hash_file(c["checkpoint"])!=c["sha256"]:
                raise ValueError("Closure candidate identity mismatch")
            candidates.append(dict(method=m,seed=s,checkpoint=c["checkpoint"],sha256=c["sha256"],
                selection_block=item["block"],selection_confirmed=item["confirmed"]))
    decision=load(root/"E/admission.json")
    freeze_file(root/"F/final-selection.json",dict(closed=True,wm_included=bool(decision["admitted"]),
        wm_reason=decision.get("reason") or f"E admission recorded admitted={decision['admitted']}",
        closure_receipts=[str(p) for p in sources],new_candidates=candidates))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("screen","confirm","review","close-wm","seal"))
    p.add_argument("--root",required=True,type=Path);p.add_argument("--method",choices=METHODS)
    p.add_argument("--block",type=int,choices=range(1,9));p.add_argument("--seed",type=int,choices=SEEDS)
    a=p.parse_args()
    if a.action=="screen":screen(a.root,a.method,a.block)
    elif a.action=="confirm":confirm(a.root,a.method,a.block,a.seed)
    elif a.action=="review":review(a.root,a.method,a.block)
    elif a.action=="close-wm":close_wm(a.root)
    else:seal(a.root)


if __name__=="__main__":
    main()
