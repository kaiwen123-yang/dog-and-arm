"""Feature-gated onboard policies and paired residual admission. Seeds and origins never pool."""
from scripts.mm07.common import ROOT,REG,read
def conditional_jobs():
    from scripts.mm07.controller import job,suite,sc,visual_pass,note,allow,get
    jobs=[]
    gates=list((ROOT/"gates").glob("visual-*.json"))
    skill=list((ROOT/"gates").glob("navigation-skill-*.json"))
    if not gates and not skill:return jobs
    confs={}
    for e in ("E0","E1","E2","E3"):
        rows=sorted((ROOT/"L3"/e).glob("rung-*.json"),key=lambda p:int(p.stem.split("-")[-1]))
        if rows:confs[e]=read(rows[-1])
    if not gates:
        for e,r in confs.items():
            eng=sc(f"L4/{e}/u{r['updates']}-128")
            if not eng or eng["n"]!=128 or eng["settled"]<116 or any(t["settled"]<26 for t in eng["by_task"].values()):continue
            g=read(skill[0]);note("early-"+e,dict(passed=True,oracle=g["policy"],sensor=r["path"],skill="navigation only"))
            allow("visual_rollouts",True,262144,"early-visual-navigation-"+e)
            f=g["family"];s=g["seed"];u=65536;folder=ROOT/f"L3/visual/{e}/{s}"
            jobs.append((2,job(f"visual-skill-{e}-{s}","production","visual",[f,s,u,r["path"]],folder/f"rung-{u}.json",0,1,3,4500)))
            policy=get(folder/f"rung-{u}.json")
            if policy:jobs.append((2,suite("panel",f"visual-skill/{e}/{s}",dict(policy=policy["policy"],sha=policy["sha256"],vision=r["path"],controller="visual",n=128,end_phase=2),2)))
            break
        return jobs
    f=read(gates[0])["family"];s0=1701
    # Lock sensor weights before the first policy update. The second wrist camera encoder is compared in L3.
    options=[x for x in ("E0","E2","E3") if x in confs]
    if len(options)<3:return jobs
    decision=note("sensor-pilots",dict(family=f,sensors={e:confs[e]["path"] for e in options},passed=True));sensors=read(decision)["sensors"]
    def visual(e,s,u,pilot):
        folder=ROOT/f"L3/visual/{e}/{s}";p=get(folder/f"rung-{u}.json")
        if not p:jobs.append((2,job(f"visual-{e}-{s}-{u}","production","visual",[f,s,u,sensors[e]],folder/f"rung-{u}.json",0,1,3,4500)));return
        tag=f"visual/{e}/{s}/u{u}";op=dict(policy=p["policy"],sha=p["sha256"],vision=sensors[e],controller="visual",n=128)
        jobs.append((2,suite("panel",tag+"/dev",op,2)))
        if not pilot:
            jobs.append((3,suite("dagger",tag+"/dagger",op|dict(role="visual_rollouts",split="train",n=32,offset=900000+(s-1701)*1000),2)))
            if visual_pass(sc(tag+"/dev")):jobs.append((1,suite("panel",tag+"/confirm",op|dict(split="confirmation"),2)))
        return p,sc(tag+"/dev"),sc(tag+"/confirm")
    for e in options:visual(e,s0,65536,True)
    dev={e:sc(f"visual/{e}/1701/u65536/dev") for e in options}
    if not all(dev.values()):return jobs
    e=read(note("selected-sensor",dict(passed=True,variant=max(options,key=lambda k:(dev[k]["full"],dev[k]["settled"],dev[k]["reached"])))) )["variant"]
    passed={}
    for s in REG["seeds"]:
        r=visual(e,s,262144,False)
        if r and visual_pass(r[1]) and visual_pass(r[2]):passed[s]=r[0]
    if len(passed)>=2:
        allow("residual_rl_comparison",True,6291456,"confirmed-visual-"+e)
        # Both arms start at each seed's identical frozen visual parent. A missing third parent waits for its own package.
        for s in REG["seeds"]:
            parent=get(ROOT/f"L3/visual/{e}/{s}/rung-262144.json")
            if not parent:continue
            for arm in ("R-BC","R-WM"):
                folder=ROOT/f"residual/{e}/{s}/{arm}"
                jobs.append((2,job(f"residual-{e}-{s}-{arm}","residual","residual",[e,s,arm,parent["policy"],sensors[e]],folder/"complete.json",2,1,3,3500)))
    return [(p,j) for p,j in jobs if not __import__("pathlib").Path(j["out"]).exists()]
