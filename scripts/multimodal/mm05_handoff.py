"""Choose a single B family, then compare its trained actuator on the original four doors."""
import sys
from scripts.multimodal.mm05_common import *
from scripts.multimodal.mm05_cases import conditions,evaluate,score,rank


def run(block):
    ref=read(ROOT/"A/A0-initial-parent.json")
    prev=ref if block==1 else read(ROOT/"A/A1-main-low.json")
    families={}
    for method in ("L05-BC","L05-PPO"):
        stats=[read(ROOT/f"B/{method}/{s}/block{block}/result.json")["development"] for s in SEEDS]
        families[method]=(sum(x["passed"] for x in stats),min(x["passed"] for x in stats),
                          sum(len(x["raw_ids"]) for x in stats),-sum(x["support"] for x in stats))
    family=max(families,key=families.get)
    fullcompare(block,family,{s:ROOT/f"B/{family}/{s}/block{block}/full.pt" for s in SEEDS},ref,prev,families)


def locked_family():
    methods=("L05-BC","L05-PPO");scores={m:[] for m in methods}
    for m in methods:
        for seed in SEEDS:
            p=ROOT/f"B/{m}/{seed}/block1/result.json"
            if p.exists():scores[m].append(read(p)["development"]["passed"])
    for m,other in (methods,methods[::-1]):
        upper=sum(scores[other])+40*(len(SEEDS)-len(scores[other]))
        if len(scores[m])==3 and sum(scores[m])>upper:
            return dict(winner=m,observed=scores,winner_score=sum(scores[m]),other_max=upper)
    return None


def early():
    proof=locked_family()
    if proof is None:raise RuntimeError("The remaining local results can still change the family")
    family=proof["winner"];ref=read(ROOT/"A/A0-initial-parent.json")
    paths={s:ROOT/f"B/{family}/{s}/block1/full.pt" for s in SEEDS}
    for s,p in paths.items():
        if digest(p)!=read(p.parent/"result.json")["sha256"]:raise ValueError((s,"unfrozen B candidate"))
    fullcompare(1,family,paths,ref,ref,proof,precompute=True)


def fullcompare(block,family,checkpoints,ref,prev,local,precompute=False):
    import fcntl
    lock=ROOT/f"A/handoff-{block}.lock"
    with lock.open("a") as guard:
        fcntl.flock(guard,fcntl.LOCK_EX)
        return _fullcompare(block,family,checkpoints,ref,prev,local,precompute)


def _fullcompare(block,family,checkpoints,ref,prev,local,precompute):
    base=ROOT/f"A/handoff-{block}";rows={"base":[],"candidate":[]};ids={}
    for seed,path in checkpoints.items():
        high=prev["selected"][str(seed)]
        ident=identity(high["high"],path,high["high_kind"])
        p=base/f"candidate/{seed}/package.json"
        write(p,dict(method=family,identity=ident))
        rows["candidate"]+=evaluate(p,p.parent,conditions(["tr_nominal"]),"handoff",family,4)
        ids[str(seed)]=ident
        if block==1:
            p=base/f"base/{seed}/package.json";write(p,dict(identity=high))
            rs=evaluate(p,p.parent,conditions(["tr_nominal"]),"handoff","A0-base",4)
        else:
            folder=Path(prev["source_folders"][str(seed)])
            rs=[read(folder/f"{i:03d}/result.json") for i in range(4)]
        rows["base"]+=rs
    scores={k:score(v) for k,v in rows.items()};use=rank(scores["candidate"])>rank(scores["base"])
    folders={str(s):str(base/f"candidate/{s}") if use else (str(base/f"base/{s}") if block==1 else prev["source_folders"][str(s)]) for s in SEEDS}
    destination={1:"A/A1-main-low.json",2:"A/B2-handoff.json","GPU":"A/GPU-handoff.json"}[block]
    if precompute:destination="A/early-matrix-result.json"
    write(ROOT/destination,dict(selected=ids if use else prev["selected"],candidate_family=family,candidate_selected=use,
       family=family if use else prev["family"],local_families=local,full_task=scores,source_folders=folders,
       decision_rule="family aggregate success, ordered events, settle, support/contact failure, P95 station error",
       main_low_frozen=block==1 and not precompute))


if __name__=="__main__":
    if sys.argv[1]=="prefetch":early()
    else:run(int(sys.argv[1]))
