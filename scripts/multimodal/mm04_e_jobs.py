"""MM04 E admission uses held-out native development paths and fresh checkpoint reloads."""
import argparse
import collections
from pathlib import Path
from statistics import median
import json

SEEDS=(1701,1702,1703)
METHODS=("H8-current","CF32-current")
DEV=("tr_nominal","va_pose")
def read(p):return json.loads(Path(p).read_text())
def probe(root,kind,seed):return root/"E/probe"/kind/f"seed{seed}/block0"
def confirmation(root,kind,seed,rep): return root/"E/confirmation"/kind/f"seed{seed}"/f"reload{rep}"
def seedparents(root,s):return root/f"C/belief/seed{s}/full.pt",root/f"B/warm/seed{s}/full.pt"
def de_args(root,s,stage,block,variant):
    from scripts.multimodal.mm04_evidence import LEGACY
    belief,low=seedparents(root,s)
    return ["--stage",stage,"--legacy",LEGACY,"--seed",s,"--variant",variant,"--block",block,
            "--belief",belief,"--low",low]

def e_jobs(root,make):
    from scripts.multimodal.mm04_evidence import LEGACY
    for s in SEEDS:
        grad=LEGACY/f"B/rounds/r104/H9-WM/seed{s}/paired/applied.jsonl"
        yield make(f"E-r104-gradients-{s}","mm04_e_jobs",["gradients","--seed",s],f"E/historical/gradients-{s}.json",[grad])
        yield make(f"E-historical-support-{s}","mm04_e_jobs",["inventory","--seed",s],f"E/historical/seed{s}.json",
            [root/"inputs/legacy.ready"])
    probes=[probe(root,m,s)/"actual.json" for m in (*METHODS,"no-WM") for s in SEEDS]
    screening=root/"E/screening.json"
    yield make("E-screen","mm04_e_jobs",["screen"],screening,probes)
    if not screening.exists():return
    screen=read(screening); selected=screen["selected"]; seeds=screen["qualified_seeds"]
    confirmations=[]
    for s in (SEEDS if selected else ()):
        direction=root/f"E/direction/{selected}/seed{s}/block0/actual.json"
        yield make(f"E-direction-{s}","mm04_de",de_args(root,s,"direction",0,selected),direction,[screening],1,1,
                   extra_physics_substeps=15360)
    for s in seeds:
        for m in ("no-WM",selected):
            for rep in range(3):
                product=confirmation(root,m,s,rep)/"cases.json"
                confirmations.append(product)
                yield make(f"E-confirm-{m}-{s}-{rep}","mm04_e_jobs",["confirm","--variant",m,"--seed",s,"--rep",rep],
                           product,[screening,probe(root,m,s)/"latest.pt"],1,1,confirmation_episodes=8)
    dirs=[root/f"E/direction/{selected}/seed{s}/block0/actual.json" for s in SEEDS] if selected else []
    yield make("E-admit","mm04_e_jobs",["admit"],root/"E/admission.json",[screening,*confirmations,*dirs])
    for block in range(1,9):
        active=root/f"E/active/block{block}.json"
        if block>1:
            reviews=[root/f"D/review/{m}/block{block-1}/review.json" for m in ("M-BC","M-RL","M-RL-WM")]
            yield make(f"E-release-block-{block}","mm04_e_jobs",["eligibility","--block",block],
                       root/f"E/eligibility/block{block}.json",[root/f"E/relative/block{block-1}.json",*reviews])
        for s in SEEDS:
            evidence=root/f"D/main/M-BC/seed{s}/block{block}/actual.json"
            anchor=root/f"E/anchors/shared/seed{s}/block{block}/actual.json"
            model=root/f"E/model/shared/seed{s}/block{block}/actual.json"
            yield make(f"E-main-anchors-{s}-{block}","mm04_de",de_args(root,s,"anchors",block,"shared"),anchor,[active,evidence],anchors=384)
            yield make(f"E-main-model-{s}-{block}","mm04_de",de_args(root,s,"model",block,"shared"),model,
                       [active,anchor,root/f"E/model/shared/seed{s}/block{block-1}/actual.json"],1,1,
                       WM=2000,extra_recovery_substeps=122880)
        pairs=[root/f"D/main/{m}/seed{s}/block{block}/actual.json" for s in SEEDS for m in ("M-RL","M-RL-WM")]
        yield make(f"E-relative-block-{block}","mm04_e_jobs",["relative","--block",block],
                   root/f"E/relative/block{block}.json",[active,*pairs])

def key(row):return row["scene"],row["side"],row["goal"]
def comparison(candidate,control):
    """Episode repetitions per original public condition. The prespecified next event is settle."""
    def summarize(reps):
        counts=collections.defaultdict(list)
        for rep in reps:
            if len(rep)!=8 or len(set(map(key,rep)))!=8 or {r["scene"] for r in rep}!=set(DEV):
                raise ValueError("Expected the same two scenes and four task commands on every reload")
            for x in rep:
                if not x["evaluation"] or x["origin"]!="frame0" or x["teacher_intervals"]:raise ValueError("mixed evidence")
                failure=(x.get("first_failure") or {}).get("reason","")
                counts[key(x)].append((len(x["events"]),int("contact" in failure or "support" in failure)))
        return counts
    c,b=summarize(candidate),summarize(control)
    if set(c)!=set(b):raise ValueError("condition mismatch")
    by=collections.defaultdict(list)
    for k in c: by[k[1:]].append((median(x[0] for x in c[k]),median(x[0] for x in b[k])))
    gained=sum(median(x for x,y in v)>=median(y for x,y in v)+1 for v in by.values())
    settle=lambda x:sum(sum(n>=2 for n,_ in v)/len(v) for v in x.values())/8
    failures=lambda x:sum(sum(f for _,f in v)/len(v) for v in x.values())/8
    settle_gain=settle(c)-settle(b)
    failure_change=failures(c)-failures(b)
    total=sum(median(n for n,_ in v) for v in c.values())-sum(median(n for n,_ in v) for v in b.values())
    return dict(tasks_higher=gained,settle_gain=settle_gain,support_or_collision_change=failure_change,
                net_events=total,qualified=gained>=2 or (settle_gain>0 and failure_change<=0))

def screen(root):
    from scripts.multimodal.mm03_b import freeze_file
    eligible=[]
    missing={}
    for method in METHODS:
        missing[method]=[s for s in SEEDS if read(probe(root,method,s)/"actual.json").get("bc_updates")!=512 or
                         not (probe(root,method,s)/"development.json").is_file()]
        if not missing[method]:eligible.append(method)
    if not eligible:
        freeze_file(root/"E/screening.json",dict(selected=None,qualified_seeds=[],incomplete_seeds=missing,
            reason="No complete registered three-seed model probe with development assessments"))
        return
    analyses={m:{s:comparison([read(probe(root,m,s)/"development.json")],
                               [read(probe(root,"no-WM",s)/"development.json")]) for s in SEEDS} for m in eligible}
    # All decisions use only the registered development cases. Ties favor cheaper H8.
    selected=max(eligible,key=lambda m:(sum(x["qualified"] for x in analyses[m].values()),
        sum(x["tasks_higher"] for x in analyses[m].values()),sum(x["net_events"] for x in analyses[m].values())))
    qualified=[s for s in SEEDS if analyses[selected][s]["qualified"]]
    seeds=qualified[:2] if len(qualified)>=2 else []
    if seeds:
        from scripts.multimodal.mm04_budget import reserve_confirmation
        if not reserve_confirmation(root,"E-probe-comparison",48*len(seeds)):seeds=[]

    freeze_file(root/"E/screening.json",dict(selected=selected,qualified_seeds=seeds,incomplete_seeds=missing,screening={m:{str(k):v for k,v in t.items()} for m,t in analyses.items()},
        predeclared_next_event="settle",confirmation="three independent cold process launches per arm and qualifying seed",
        direction_budgets="one selected objective only; all three seeds x up to 16 states, three native alternatives"))

def confirmed(root,s,m,rep):
    import numpy as np
    import torch
    from types import SimpleNamespace
    from scripts.multimodal.mm04_de import Lane,evalset,digest
    from scripts.multimodal.mm04_de_learning import Frozen,Learner
    from scripts.multimodal.mm04_evidence import LEGACY
    ck=probe(root,m,s)/"latest.pt"
    pack=torch.load(ck,map_location="cpu",weights_only=False)
    identity=pack["identity"]; belief=Path(identity["parent"]); low=Path(identity["low"])
    if digest(belief)!=identity["parent_sha256"] or digest(low)!=identity["low_sha256"]:raise ValueError("Frozen asset changed")
    base=Frozen(belief,low,"cuda");learner=Learner(96,"cuda");learner.load(pack["learning"])
    args=SimpleNamespace(root=root,legacy=LEGACY,seed=s,stage="confirm",variant=m,block=0,belief=belief,low=low)
    lane=Lane(args,base,learner,np.random.default_rng(s))
    folder=confirmation(root,m,s,rep)
    try:evalset(args,lane,folder,ck,DEV,"cases")
    finally:lane.close()

def admit(root):
    from scripts.multimodal.mm03_b import freeze_file
    info=read(root/"E/screening.json");selected=info["selected"]
    result={}
    for s in info["qualified_seeds"]:
        def loads(m):return [read(confirmation(root,m,s,k)/"cases.json") for k in range(3)]
        result[s]=comparison(loads(selected),loads("no-WM"))
    passed=sum(r["qualified"] for r in result.values())>=2
    record=dict(admitted=passed,selected=selected,repeated={str(s):v for s,v in result.items()},confirmations_paid=48*len(result),
                direction=[str(root/f"E/direction/{selected}/seed{s}/block0/actual.json") for s in SEEDS] if selected else [])
    freeze_file(root/"E/admission.json",record)
    if passed:
        freeze_file(root/"E/admitted.json",record)
        freeze_file(root/"E/active/block1.json",dict(block=1,admission=str(root/"E/admission.json"),streak_without_gain=0))

def relative(root,block):
    from scripts.multimodal.mm03_b import freeze_file
    comparisons={}
    for s in SEEDS:
        def rows(m):return [read(root/f"D/main/{m}/seed{s}/block{block}/development.json")]
        comparisons[s]=comparison(rows("M-RL-WM"),rows("M-RL"))
    previous=read(root/f"E/active/block{block}.json")["streak_without_gain"]
    gained=sum(v["qualified"] for v in comparisons.values())>=2
    streak=0 if gained else previous+1
    record=dict(block=block,first_unpaired_block=block+1 if streak>=2 else None,paired={str(s):v for s,v in comparisons.items()},streak_without_gain=streak,closed=streak>=2)
    freeze_file(root/f"E/relative/block{block}.json",record)

    if streak>=2:freeze_file(root/"E/closed-main-model.json",record)


def eligibility(root,block):
    from scripts.multimodal.mm03_b import freeze_file
    prev=read(root/f"E/relative/block{block-1}.json")
    methods=("M-BC","M-RL","M-RL-WM")
    eligible={m:read(root/f"D/review/{m}/block{block-1}/review.json")["next_seeds"] for m in methods}
    released=not prev["closed"] and all(set(v)==set(SEEDS) for v in eligible.values())
    status=dict(block=block,previous=block-1,streak_without_gain=prev["streak_without_gain"],eligible=eligible,released=released)
    freeze_file(root/f"E/eligibility/block{block}.json",status)
    if released:freeze_file(root/f"E/active/block{block}.json",status)
    elif not (root/"E/closed-main-model.json").exists():
        freeze_file(root/"E/closed-main-model.json",dict(block=block-1,first_unpaired_block=block,closed=True,
            reason="at least one paired recipe did not register all three seeds for the next block",eligible=eligible))

def gradients(root,s):
    import numpy as np
    from scripts.multimodal.mm04_evidence import LEGACY
    from scripts.multimodal.mm03_b import freeze_file
    source=LEGACY/f"B/rounds/r104/H9-WM/seed{s}/paired/applied.jsonl"
    entries=[json.loads(line) for line in source.read_text().splitlines()]
    stats={}
    for k in ("grad_bc","grad_trajectory","gradient_cosine","coefficient","preclip_by_group","postclip_by_group","actual_adam_delta_l2"):
        vals=np.array([e[k] for e in entries],dtype=float)
        stats[k]=dict(mean=vals.mean(axis=0).tolist(),p05=np.quantile(vals,.05,axis=0).tolist(),p95=np.quantile(vals,.95,axis=0).tolist())
    freeze_file(root/f"E/historical/gradients-{s}.json",dict(state="completed",source=str(source),applied=len(entries),
        statistics=stats,new_updates=0,new_native_substeps=0))

def inventory(root,s):
    from scripts.multimodal.mm04_evidence import LEGACY
    from scripts.multimodal.mm03_b import freeze_file
    import numpy as np
    rows=[]
    for ep in sorted((LEGACY/"B/rounds/r104/collect").glob(f"*H9_{s}_*/episode")):
        meta=read(ep/"metadata.json")
        source=np.load(ep/"execution_source.npy")
        phase=np.load(ep/"judge_phase.npy")
        fingers=np.load(ep/"contact.npy")
        rows.append(dict(path=str(ep),groups=[int(((source==0)&(phase//2==i)).sum()) for i in range(6)],
            bilateral=int(((source==0)&(fingers.min(1)>.01)).sum()),student=int((source==0).sum())))
    if len(rows)!=24:raise ValueError("Expected the registered 24 H9 collect episodes")
    path=LEGACY/f"B/rounds/r104/H9-WM/seed{s}/paired/applied.jsonl"
    gradients={}
    if path.exists():
        entries=[json.loads(line) for line in path.read_text().splitlines()]
        for k in entries[0]:
            if any(t in k.lower() for t in ("grad","norm","clip","cos","delta")):
                v=[x[k] for x in entries if k in x and type(x[k]) in (float,int,list)]
                if v:
                    vals=np.asarray(v,dtype=float)
                    gradients[k]=dict(n=len(v),mean=np.mean(vals,axis=0).tolist(),p95=np.quantile(vals,.95,axis=0).tolist())
    freeze_file(root/f"E/historical/seed{s}.json",dict(state="completed",classification="archived MM03 training observations",
        members=rows,recorded_wheel_loads=(ep/"wheel_load.npy").exists(),gradient_log=str(path),
        gradient_log_present=path.exists(),gradient_summary=gradients,
        new_updates=0,new_physics_substeps=0))

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("action",choices=("screen","confirm","admit","relative","inventory","eligibility","gradients"))
    p.add_argument("--root",required=True,type=Path);p.add_argument("--seed",type=int)
    p.add_argument("--variant",choices=(*METHODS,"no-WM"));p.add_argument("--rep",type=int);p.add_argument("--block",type=int)
    args=p.parse_args()
    if args.action=="screen":screen(args.root)
    elif args.action=="admit":admit(args.root)
    elif args.action=="confirm":confirmed(args.root,args.seed,args.variant,args.rep)
    elif args.action=="relative":relative(args.root,args.block)
    elif args.action=="eligibility":eligibility(args.root,args.block)
    elif args.action=="gradients":gradients(args.root,args.seed)
    else:inventory(args.root,args.seed)
