"""Review the live run without modifying the formal scorer or unlocking any test scenes."""
from scripts.mm08.runtime import *
from scripts.mm08.public_state import checkpoint,signature
from collections import Counter,defaultdict
import subprocess,sys,statistics,math
PUBLIC=REPO/"results/multimodal/mm08_20261210"
def qualifies(rows,gate):
    # One package evaluated on one split. No pooled seeds or donated tasks.
    if len(rows)!=128 or len({r["draw"] for r in rows})!=128:return False
    if len({r["actor_sha"] for r in rows})!=1 or not rows[0]["actor_sha"]:return False
    if any(not r["terminal"] or r.get("assisted",True) for r in rows):return False
    groups=[[r for r in rows if r["task"]==t] for t in TASKS]
    if any(len(g)!=32 for g in groups):return False
    if gate=="G3":
        return all(r["inherited"]==2 for r in rows) and sum(r["new_grip"] for r in rows)>=103 and min(sum(r["new_grip"] for r in g) for g in groups)>=22
    if gate=="G4":
        return (all(r["inherited"]==0 for r in rows) and sum(r["full_from_start"] for r in rows)>=64 and
            min(sum(r["full_from_start"] for r in g) for g in groups)>=1 and sum(r["events"]>=2 for r in rows)>=126 and
            min(sum(r["events"]>=2 for r in g) for g in groups)>=31)
    raise ValueError(gate)
def gates(rows):
    groups={k:[r for r in rows if r["id"].startswith(k+"-")] for k in ("fork","qual","recovery","nav")}
    qa,rb=groups["qual"],groups["recovery"]
    def check(a,n,scope):
        return len(a)==n and len({v["draw"] for v in a})==n and all(v["terminal"] and v["events"]==12 and v["success"] and v["split"]==scope for v in a) and all(sum(r["task"]==t for r in a)==n//4 for t in TASKS)
    g2=check(qa,256,"teacher_qualification") and check(rb,96,"development") and all(r["first_boundary"] and r["source_replay_max_abs"]==0 for r in rb)
    by=defaultdict(list)
    for v in rows:
        if v.get("panel") in ("G3","G4") and v["split"] in ("dev","confirmation"):
            by[v["panel"],v["family"],v["seed"],v["actor_sha"],v["split"]].append(v)
    ok=defaultdict(set)
    for (gate,family,seed,h,split),a in list(by.items()):
        b=by.get((gate,family,seed,h,"confirmation"),[])
        if split=="dev" and qualifies(a,gate) and qualifies(b,gate) and not ({v["draw"] for v in a}&{v["draw"] for v in b}):ok[gate,family].add(seed)
    approved={k:sorted(f for (stage,f),seeds in ok.items() if stage==k and len(seeds)>=2) for k in ("G3","G4")}
    g5=[]
    import numpy as np
    for p in (R/"perception/panels").glob("*.json"):
        a=read(p)
        if not a.get("model_sha") or p.stem!=a["model_sha"]:continue
        panels=[a.get(k,[]) for k in ("perception_dev","perception_confirm")]
        if not all(len(z)>=64 and len({v["draw"] for v in z})==len(z) and all(not v["rejected"] for v in z) and np.quantile([v["xy_mm"] for v in z],.95)<=5 and np.quantile([v["yaw_deg"] for v in z],.95)<=.5 for z in panels):continue
        if not ({r["draw"] for r in panels[0]} & {r["draw"] for r in panels[1]}):g5.append(p.stem)
    return dict(at=now(),G1=dict(paired_branches=len(groups["fork"]),decision="prioritize pregrasp geometry, no formal release"),
        G2=dict(passed=g2,qualification=[sum(v["success"] for v in qa),len(qa),256],recovery=[sum(v["success"] for v in rb),len(rb),96]),
        G3=dict(families=approved["G3"],passed=bool(approved["G3"])),G4=dict(families=approved["G4"],passed=bool(approved["G4"])),G5=dict(models=g5,passed=bool(g5)))
def actions(rows,g):
    nav=[a for a in rows if a["id"].startswith("nav-")]
    if len(nav)==128:
        def score(v):
            s=[x for x in nav if x["id"].split("-")[1]==v]
            assert len(s)==32 and len({x["draw"] for x in s})==32
            return (sum(x["events"]>=2 for x in s),sum(x["events"]>=1 for x in s),-sum(x["last"]["station_error_m"] for x in s))
        best=max(["E0","E1","E2","E3"],key=score)
        seal(R/"plans/vision-replacement.json",[dict(name=f"replace-{best}-{variant}-{i:03}",role="L5_closed",mode="vision",i=i,variant=best,split="dev",end=2,replace=variant,trace=True) for i in range(32) for variant in ("xy","yaw","xy+yaw")])
    for k in ["G2","G3","G4","G5"]:
        if not g[k]["passed"]:continue
        p=R/"gates"/(k+".json")
        if not p.exists():write(p,dict(evidence=g[k],actions=REG["release"][k],at=now()))
        if k=="G2":
            seal(R/"plans/v2-train.json",[dict(name=f"newlabels-{i:04}",role="L3",mode="v2",i=i,split="train",lead=.003,collect=True) for i in range(256)])
def summary():
    rows=[read(x) for x in sorted(R.glob("cases/*/result.json"))]
    q=read(R/"queue/live.json");g=gates(rows);actions(rows,g);write(R/"gates/live.json",g)
    stats=defaultdict(list)
    for a in rows:
        name=a["id"].split("-")[0]
        stats[name].append(a)
    s={k:dict(n=len(v),new_grips=sum(r["new_grip"] for r in v),suffix_success=sum(r["success"] and r["inherited"]>0 for r in v),
        frame0_full=sum(r["full_from_start"] and r["mode"]!="fork" for r in v),paid=sum(r["paid"] for r in v),substeps=sum(r["substeps"] for r in v)) for k,v in stats.items()}
    return q,g,rows,s
def publish(q,g,rows,s):
    dest=PUBLIC
    dest.mkdir(parents=True,exist_ok=True)
    with atomic(dest/"cases.jsonl") as f:
        for v in rows:
            v={k:z for k,z in v.items() if k not in ("event_log","last")}
            v["official_score"]=bool(v.get("panel")=="frozen-final" and v.get("split")=="final" and not v.get("assisted",True))
            if v["mode"]=="fork":
                v["diagnostic_intervention"]=True
                v["full_from_start"]=False
            f.write((json.dumps(v,ensure_ascii=False)+"\n").encode())
    history=[json.loads(v) for v in (R/"queue/resources.jsonl").read_text().splitlines() if v.strip()]
    a,b=history[max(0,len(history)-16)],history[-1]
    cores=(b["cpu_usec"]-a["cpu_usec"])/max(1.,(b["epoch"]-a["epoch"])*1e6)
    write(dest/"status.json",dict(at=now(),gates=g,by_mode=s,queue=q["pending"],active=len(q["running"]),faults=q["faults"],paid=read(R/"ledger/budget.json")["roles"],cpu_cores=cores,gpu=q["gpu"],real_motion=0))
    ledger={}
    for p in sorted((R/"private").glob("mm0*.jsonl")):
        with p.open("rb") as f:
            f.seek(max(0,p.stat().st_size-8192));tail=f.read().splitlines()
        try:x=json.loads(tail[-1])
        except (ValueError,IndexError):continue
        if x["kind"]=="summary":ledger[p.stem]=x
    shipping,advance=checkpoint(dest)
    write(dest/"storage/server-inventory.json",dict(at=now(),completed_roots=ledger,deleted=shipping["removed"],logical_bytes_removed=shipping["source_logical_bytes_removed"],observed_free_delta=shipping["observed_free_space_delta_during_unlinks"],expected_roots=6))
    for f in ["storage/github-verified.json","L3/pilot-v1/done.json"]:
        if (R/f).is_file():write(dest/f,read(R/f))
    for p in (R/"L3/pilot-v1").glob("*/curve.jsonl"):
        with atomic(dest/"L3"/p.parent.name/"curve.jsonl") as f:f.write(p.read_bytes())
    with atomic(dest/"resources.jsonl") as f:
        for h in history:
            f.write((json.dumps({k:h[k] for k in ("at","epoch","cpu_usec","memory","free","gpu","done","pending","paid","faults")})+"\n").encode())
    day=now()[:10];previous=subprocess.check_output(["git","rev-parse","--short=12","HEAD"],text=True).strip()
    line=f"\n### {day} {now()[11:16]} · D54 队列实测\n\n上一提交 {previous}。独立队列已完成 {q['done']} 项，活动及预留 {len(q['running'])} 项，故障 {len(q['faults'])} 项。共落盘 {len(rows)} 条回执，含短回归和吞吐抽样。原生已结算 {sum(v['paid'] for k,v in q['paid'].items() if k!='warp'):,} 次决策，Warp 另计 {q['paid']['warp']['paid']:,}。近期容器平均 {cores:.1f} 核，整卡 {q['gpu']['utilization']}%，占用 {q['gpu']['used_MiB']} MiB。G2 从头成功、实测、要求为 {g['G2']['qualification']}，恢复为 {g['G2']['recovery']}。存储盘点已完成 {len(ledger)}/6 个历史运行根，服务器已回读 {shipping['members']} 件，移除 {shipping['removed']} 个中间权重，逻辑 {shipping['source_logical_bytes_removed']:,} 字节。感知训练已有 {advance['verified_views'].get('valid',0)}/5,000 条经校验轨迹。后续仅按已解锁条件调度。[逐案](../results/multimodal/mm08_20261210/cases.jsonl) · [进度](../results/multimodal/mm08_20261210/status.json)\n"
    with open(REPO/"logs/DAILY_PROGRESS.md","a",encoding="utf8") as f:f.write(line)
    if not (REPO/"DAILY_WORK_LOG.md").read_text().count(f"MM08 · {day}"):
        with open(REPO/"DAILY_WORK_LOG.md","a",encoding="utf8") as f:f.write(f"\n- [MM08 · {day} 运行节点](logs/DAILY_PROGRESS.md)\n")
    rel=str(dest.relative_to(REPO))
    subprocess.run(["git","add","--sparse","--",rel,"logs/DAILY_PROGRESS.md","DAILY_WORK_LOG.md"],check=True)
    subprocess.run(["git","commit","-qm",f"MM08 实测进展 {q['done']} 项，更新逐案、资源、门控和存储回执","--",rel,"logs/DAILY_PROGRESS.md","DAILY_WORK_LOG.md"],check=True)
    push()
def push():
    subprocess.run(["git","push","origin","HEAD:refs/heads/main"],check=True)
    remote=subprocess.check_output(["git","ls-remote","origin","refs/heads/main"],text=True).split()[0]
    assert remote==subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    append(R/"queue/publication.jsonl",dict(at=now(),commit=remote))
def main():
    with mutex(R/"follow.lock",False):
        while True:
            if (R/"queue/HOLD_PUBLISH").exists():return
            q,g,rows,s=summary()
            old=read(R/"queue/published.json") if (R/"queue/published.json").exists() else {}
            stage=[g[k]["passed"] for k in ("G2","G3","G4","G5")]
            idle=not any(q["pending"].values()) and not q["running"]
            stamp=dict(**signature(),day=now()[:10],stage=stage,thousands=q["done"]//1000,idle=idle,inventory=len([p for p in (R/"logs/inventory.log").read_text().splitlines() if '"kind": "summary"' in p]))
            if stamp!=old:
                try:
                    if (R/"queue/push-pending.json").is_file():
                        push();(R/"queue/push-pending.json").unlink()
                    else:publish(q,g,rows,s)
                    write(R/"queue/published.json",stamp)
                except Exception as exc:
                    append(R/"queue/publish-failures.jsonl",dict(at=now(),error=repr(exc)))
                    if subprocess.check_output(["git","rev-list","--count","origin/main..HEAD"],text=True).strip()!="0":write(R/"queue/push-pending.json",stamp)
            if idle and stamp["finished_shipping"] and stamp["pipeline"]=="complete" and stamp["inventory"]==6 and (R/"queue/published.json").is_file() and read(R/"queue/published.json")==stamp:return
            time.sleep(60)
if __name__=="__main__":main()
