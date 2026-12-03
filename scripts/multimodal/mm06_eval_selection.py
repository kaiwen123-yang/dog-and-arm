"""Pre-registered equal-block development, continuation and all-frozen public evaluation."""
from collections import Counter,defaultdict
from pathlib import Path
import itertools
import subprocess

from scripts.multimodal.mm06_eval import *

MATCHED=(("tr_nominal","pull",25),("tr_nominal","push",25))
HIST=ROOT/"F/history-dev.json"


def key(r):return r["scene"],r["side"],int(r["goal"])


def identity(k):return "/".join(map(str,k))


def metrics(r,historical=False):
    events=r["ordered_event_count"]
    settle=r.get("peak_continuous_settle_s")
    angle=r.get("constraint_valid_grip_open_deg")
    # An upper bound rules out invented gains where older runs have only endpoint measurements.
    if settle is None:
        settle=1. if events>=1 else 0.
    if angle is None:
        angle=min(r["goal"],max(0.,r["maximum_hinge_deg"])) if events>=3 else 0.
    return events,min(1.,settle),angle


def history():
    if HIST.exists():return read(HIST)
    base=ROOT.parent
    groups=[("mm03-20261126","B/rounds/r*/development/*/result.json"),
            ("mm04-20261201","F/formal-run/**/result.json"),
            ("mm04-20261201","D/*/*/seed*/block*/development/*/result.json"),
            ("mm05-20261202","F/formal-cases/*/*/public/*/result.json"),
            ("mm05-20261202","D/main/*/*/block*/development/*/result.json")]
    best={};found=Counter()
    for root,pattern in groups:
        for p in sorted((base/root).glob(pattern)):
            r=read(p)
            if r.get("origin","frame0")!="frame0" or r.get("teacher_steps",1) or r.get("mode","pure")!="pure" or r.get("scene") not in DEV or r.get("truncated"):
                continue
            if "ordered_event_count" not in r or "maximum_hinge_deg" not in r:continue
            k=identity(key(r));v=metrics(r,True)
            cur=best.setdefault(k,dict(values=[0.,0.,0.],sources=[None]*3))
            for i,x in enumerate(v):
                if x>cur["values"][i] or cur["sources"][i] is None:
                    cur["values"][i]=x;cur["sources"][i]=str(p)
            found[root]+=1
    if set(best)!={identity(c) for c in conditions(DEV)}:
        raise ValueError("Incomplete locked historical development matrix")
    result=dict(by_condition=best,eligible_case_counts=found,selection="Historical frame0 pure public/development; missing historical settle/grip peaks use conservative upper bounds")
    write(HIST,result)
    return result


def rows(suite):
    return [read(p) for p in suite["cases"]]


def reloads(suite,idx,n,tag):
    cond=tuple(suite["conditions"][idx])
    fst=ROOT/"F/first-success/checks.json"
    if n==3 and fst.exists():
        existing=read(fst);src=existing["source"]
        if (src["sha256"]==suite["sha256"] and tuple(src[k] for k in ("scene","side","goal"))==cond):
            return [rows(c)[0] for c in existing["reloads"]]
    f=ROOT/"F/confirm-runs"/signature([tag,suite["sha256"],cond])
    if not reserve(str(f),n):return []
    return [rows(evaluate(suite["policy"],f/str(i),[cond],"reload",suite["method"],suite["seed"],suite["block"],width=1))[0] for i in range(n)]


def progress(suite,baseline,before):
    original=rows(suite)
    # A previously established approach/settle/grasp prefix may not disappear on a matched cell.
    if any(min(o["ordered_event_count"],4)<min(p["ordered_event_count"],4) for o,p in zip(original,before)):
        return dict(full=False,event=False,continuous=False,prefix_preserved=False)
    full=False;event=False;continuous=False
    for i,r in enumerate(original):
        if r["success"]:
            full=sum(v["success"] for v in reloads(suite,i,3,"frozen-full"))>=2
            if full:break
    candidates=[(i,r) for i,r in enumerate(original) if r["ordered_event_count"]>baseline[identity(key(r))]["values"][0]]
    if candidates:
        i,r=max(candidates,key=lambda t:(t[1]["ordered_event_count"],-t[0]))
        checks=reloads(suite,i,1,"new-event")
        event=bool(checks and checks[0]["ordered_event_count"]>=r["ordered_event_count"])
    def improved(r):
        old=baseline[identity(key(r))]["values"]
        events,settle,angle=metrics(r)
        return (events>=min(old[0],4) and (settle-old[1]>=.3-1e-9 or angle-old[2]>=3.-1e-9))
    pair=[(i,r) for i,r in enumerate(original) if key(r) in MATCHED]
    if len(pair)==2 and all(improved(r) for _,r in pair):
        confirmations=[reloads(suite,i,1,"matched-continuous") for i,r in pair]
        continuous=all(c and improved(c[0]) for c in confirmations)
    return dict(full=full,event=event,continuous=continuous,prefix_preserved=True)


def decision():
    dest=ROOT/"F/continuation.json"
    if dest.exists():return read(dest)
    baseline=history()["by_condition"]
    evidence={};self_progress=[]
    for m in METHODS:
        parts={}
        for seed in SEEDS:
            suite=read(location("dev",m,seed,2)/"cases.json")
            old=rows(read(location("dev",m,seed,1)/"cases.json"))
            parts[seed]=progress(suite,baseline,old)
        evidence[m]=parts
        if any(x["full"] for x in parts.values()) or any(sum(x[k] for x in parts.values())>=2 for k in ("event","continuous")):
            self_progress.append(m)
    extension=set(self_progress)
    if "M06-RL" in self_progress:extension.add("M06-BC")
    if "M06-CUR" in self_progress:extension.add("M06-RL")
    result=dict(self_progress=self_progress,extend=sorted(extension),details=evidence,wm_control="add M06-CUR if E/admission.json admitted")
    write(dest,result)
    return result


def final():
    first_checks()
    cont=decision()
    wm=read(ROOT/"E/admission.json")["admitted"]
    ext=set(cont["extend"])
    if wm:ext.update(["M06-CUR","M06-CUR-WM"])
    from scripts.multimodal.mm06_caps import funded_last_block
    last=funded_last_block(sorted(ext))
    methods=(*METHODS,"M06-CUR-WM") if wm else METHODS
    frozen=[];same=[]
    for m,s in itertools.product(methods,SEEDS):
        blocks=range(3,last+1) if m=='M06-CUR-WM' else range(1,last+1 if m in ext else 3)
        suites=[read(location("dev",m,s,b)/"cases.json") for b in blocks]
        for x in suites:same.append({k:x[k] for k in ("seed","method","block","sha256","selection_tuple","cases")})
        x=max(suites,key=lambda x:x["selection_tuple"])
        frozen.append({k:x[k] for k in ("seed","method","block","policy","sha256","selection_tuple")})
    f=ROOT/"F/frozen.json"
    spec=dict(packages=frozen,protocol_registration=digest(REG),code={p.name:digest(p) for p in sorted((REPO/"scripts/multimodal").glob("mm06*.py"))})
    if f.exists() and read(f)!=spec:raise ValueError("Previously sealed package or protocol changed")
    write(f,spec);write(ROOT/"F/same-block-dev.json",same)
    families=defaultdict(set);scores=[];suites=[]
    for c in frozen:
        m,s,b=[c[k] for k in ("method","seed","block")]
        if digest(c["policy"])!=c["sha256"]:raise ValueError("Frozen deployment digest mismatch")
        suite=evaluate(c["policy"],location("public",m,s,b),conditions(PUBLIC),"formal",m,s,b)
        suites.append(suite)
        for i,r in enumerate(rows(suite)):
            if r["success"] and sum(x["success"] for x in reloads(suite,i,3,"frozen-full"))>=2:
                families[m].add(s);break
    opened=any(len(v)>=2 for v in families.values())
    if opened:
        cfg=read(REG)["heldout"];p=REPO/cfg["source_file"]
        if digest(p)!=cfg["source_sha256"]:raise ValueError("Sealed split changed")
        scene_map={s["id"]:s for s in read(p)["scenes"]}
        if len(scene_map)!=4:raise ValueError("Expected four held-out scenes")
        gate=ROOT/"F/heldout-open.json"
        decision_record=dict(scenes=scene_map,frozen=spec,maintained_public_seeds={k:sorted(v) for k,v in families.items()})
        if gate.exists() and read(gate)!=decision_record:raise ValueError("One-time opening drift")
        write(gate,decision_record)
    for c,pub in zip(frozen,suites):
        h=evaluate(c["policy"],location("heldout",c["method"],c["seed"],c["block"]),conditions(scene_map),"heldout",c["method"],c["seed"],c["block"]) if opened else None
        scores.append(c|dict(public=pub,heldout=h))
    vids=[]
    for m in methods:
        cases=[p for x in suites if x["method"]==m for p in x["cases"]]
        chosen=max(cases,key=lambda p:(read(p)["ordered_event_count"],read(p)["peak_continuous_settle_s"],read(p)["constraint_valid_grip_open_deg"],p))
        vids.append(video(ROOT/f"F/videos/{m}-public-deepest.mp4",chosen,m+" deepest public case","formal"))
    first_checks()
    write(ROOT/"F/videos.json",dict(videos=vids,rule="Deepest ordered public prefix, then longest legal settle, constraint-valid opening and path."))
    write(ROOT/"F/formal.json",dict(packages=scores,public_denominator=sum(s["denominator"] for s in suites),
          public_success=sum(s["success"] for s in suites),heldout_opened=opened,
          heldout_denominator=sum(c["heldout"]["denominator"] for c in scores) if opened else None,
          heldout_success=sum(c["heldout"]["success"] for c in scores) if opened else None))
