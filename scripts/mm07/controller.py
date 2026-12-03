"""D54 dependency-driven execution, paid native roles, immutable rungs and independently reloaded gates."""
import collections
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from scripts.mm07 import budget
from scripts.mm07.common import ABI,ROOT,REG,PYTHON,now,read,write,digest,signature
from scripts.mm07.admit import live,snapshot

def gate_panel(frame,conditional):
    if not (frame and conditional):return False
    f,c=frame,conditional
    return bool(f["n"]==c["n"]==128 and f["settled"]>=116 and f["full"]>=64 and c["conditioned_grip"]>=103 and
               all(p["n"]==32 and p["settled"]>=26 and p["full"]>0 for p in f["by_task"].values()) and
               all(p["n"]==32 and p["conditioned_grip"]>=23 for p in c["by_task"].values()))
def visual_pass(p):
    return bool(p and p["n"]==128 and p["full"]>=39 and all(r["n"]==32 and r["full"]>0 for r in p["by_task"].values()))
def get(path):return read(path) if path.is_file() else None
def tag_key(name):return name.replace("/","-")
def job(name,component,module,args,out,native=0,heavy=0,ram=1.,vram=0):
    return dict(name=name,component=component,module=module,args=list(map(str,args)),out=str(out),native=native,heavy=heavy,ram=ram,vram=vram)
def suite(kind,tag,opts,n=2,component="production",heavy=0):
    return job(tag_key(tag),component,"suite",[kind,tag,n,json.dumps(opts,separators=(",",":"))],ROOT/"suites"/tag/"complete.json",n,heavy,1.4*n+1,500*n)
def sc(tag):return get(ROOT/"suites"/tag/"complete.json")
def note(name,obj):
    p=ROOT/"gates"/(name+".json")
    if not p.exists():write(p,obj|dict(at=now()))
    return p
def allow(role,condition,amount,label):
    proof=note(label,dict(passed=bool(condition),release_role=role,evidence=label))
    if condition:budget.release(role,amount,proof)

def tasks():
    todo=[];rungs=REG["oracle"]["optimizer_rungs"];passing=collections.defaultdict(list);observed=[]
    data=read(ROOT/"data/base.json");cost=budget.report()["roles"]
    def queue(j,priority=5):
        if not Path(j["out"]).is_file():todo.append((priority,j))
    def branch_panel(f,s,p,u,scope,n,split="development",conditioned=False,priority=4):
        tag=f"panels/{f}/{s}/u{u}/{scope}"
        spec=dict(policy=p["policy"],sha=p["sha256"],split=split,n=n,conditioned=conditioned)
        if conditioned and not sc("parents/"+split):
            queue(suite("parents","parents/"+split,dict(split=split,n=128),2),priority);return None
        queue(suite("panel",tag,spec),priority);return sc(tag)
    for first in (ROOT/"first").glob("*/source.json"):
        info=read(first);name=first.parent.name;v=ROOT/"videos"/(name+"-first-frame0.mp4")
        queue(job("first-video-"+name,"production","evidence",["render",info["case"],v,f"{name} first frame0 original judge"],v.with_suffix(".json"),0,0,1.2,300),0)
        queue(suite("repeat",f"first/{name}/reload",{"original":info["spec"]},1),0)
    for s in REG["seeds"]:
        queue(suite("deadzone",f"L0/dz/{s}",dict(seed=s),2),5)
        queue(suite("factorial",f"L0/factor/{s}",dict(seed=s),2),5)
    queue(job("history-fit","train","train",["A",1701,4096,"--probe"],ROOT/"L0/fit/rung-4096.json",0,1,2,2100),6)
    for idx in range(16):
        tag=f"L1/b{idx:02}"
        if not sc(tag):
            if idx==0:opts=dict(n=24)
            else:opts=dict(n=48,offset=idx*64)
            queue(suite("data",tag,opts,2),4);break
    queue(suite("views","L3/views0",dict(n=16),1),4)
    queue(suite("truth","L0/truth",{},1),5)
    queue(suite("contact","L5/contact",{},2),4)
    for t in range(4):
        queue(job(f"L5-cal-{t}","corrected","physical",[t],ROOT/f"development_criterion/{t}/domain.json",1,0,1.5,0),5)
    queue(job("L6-warp","warp","warp",[],ROOT/"L6/windows.json",1,1,3,6000),5)
    for e in ("E0","E1","E2","E3"):
        for u in (16384,65536,131072,262144):
            folder=ROOT/"L3"/e;receipt=get(folder/f"rung-{u}.json")
            if not receipt:
                if u==262144:
                    a=get(folder/"rung-65536.json");b=get(folder/"rung-131072.json")
                    if not a or not b or b["offline"]["xy_p95_m"]>=a["offline"]["xy_p95_m"]:break
                queue(job(f"{e}-{u}","sensors","perception",[e,u],folder/f"rung-{u}.json",0,1,3,5500 if e=="E0" else 7800),4 if u==16384 else 8)
                break
            if u==16384 or receipt["offline"]["strict_precision"]:
                tag=f"L4/{e}/u{u}"
                queue(suite("engineering",tag,dict(vision=receipt["path"],sensor_version=e,n=32),1),2)
                eng=sc(tag)
                if eng and eng["settled"]>=29 and all(t["settled"]>=.8*t["n"] for t in eng["by_task"].values()):
                    queue(suite("engineering",tag+"-128",dict(vision=receipt["path"],sensor_version=e,n=128),2),3)
    for f in "ABC":
        pilot=get(ROOT/f"L2/{f}/1701/rung-65536.json")
        fast_pilot=sc(f"panels/{f}/1701/u65536/fast")
        old_pilot=get(ROOT/f"L2/{f}/1701/rung-4096.json")
        trend=bool(pilot and fast_pilot and (fast_pilot["settled"]>0 or fast_pilot["full"]>0 or
            pilot["offline"]["key_phase_scaled_MAE"]<=.85*old_pilot["offline"]["key_phase_scaled_MAE"]))
        for s in REG["seeds"]:
            if s!=1701 and not (pilot and fast_pilot and (f=="A" or trend)):continue
            hist=[];terminal=False;folder=ROOT/f"L2/{f}/{s}"
            for u in rungs:
                p=get(folder/f"rung-{u}.json")
                if not p:
                    if u>65536 and hist:
                        first,past=hist[0],hist[-1];contract=get(ROOT/"checks/causal.json") or {}
                        met=(past["score"]-first["score"]>=.05 or (past["offline"]<=.85*first["offline"] and contract.get("passed") and
                            any((ROOT/"data/new").glob("*.json"))))
                        recent=[h for h in hist if h["u"]>=65536][-3:]
                        plateau=len(recent)==3 and max(h["score"] for h in recent)-min(h["score"] for h in recent)<.03 and min(h["offline"] for h in recent)>=.90*recent[0]["offline"] and min(h["physical"] for h in recent)>=.90*recent[0]["physical"]
                        if not met or plateau:terminal=True;break
                    queue(job(f"fit-{f}-{s}-{u}","train","train",[f,s,u],folder/f"rung-{u}.json",0,1,2,2300),3 if u==65536 and s==1701 else 7)
                    break
                fast=branch_panel(f,s,p,u,"fast",32,priority=2)
                if not fast:break
                observed.append((f,s,u,fast["full"]))
                hist.append(dict(u=u,score=max(fast["settled"],fast["full"])/32,offline=p["offline"]["key_phase_scaled_MAE"],physical=fast["minimum_tcp_m"],policy=p))
                if u in (4096,16384,65536,131072,262144):
                    tag=f"L2/dagger/{f}/{s}/{u}"
                    queue(suite("dagger",tag,dict(policy=p["policy"],sha=p["sha256"],split="train",n=24,offset=100000+10000*"ABC".index(f)+1000*(s-1701)+128*rungs.index(u)),2),5)
                # Once a quick panel shows progress, expand the frozen candidate and independent entrances.
                if fast["full"] or fast["settled"]>=8:
                    dev=branch_panel(f,s,p,u,"dev128",128,priority=4)
                    if dev and dev["settled"]>=116 and dev["full"]>=64:
                        cond=branch_panel(f,s,p,u,"dev-cond",128,conditioned=True,priority=2)
                        if gate_panel(dev,cond):
                            confirm=branch_panel(f,s,p,u,"confirm",128,"confirmation",priority=1)
                            cc=branch_panel(f,s,p,u,"confirm-cond",128,"confirmation",True,1)
                            if gate_panel(confirm,cc):passing[f].append((s,p))
                    if dev and dev["settled"]>=116 and all(v["settled"]>=26 for v in dev["by_task"].values()):
                        note(f"navigation-skill-{f}-{s}",dict(passed=True,family=f,seed=s,policy=p))
                if u==rungs[-1]:terminal=True
            if terminal and hist:
                frozen=sorted(hist,key=lambda x:(x["score"],-x["offline"],-x["u"]))[-1]
                fg=note(f"final-{f}-{s}",dict(passed=True,selection="fixed fast development skill then phase error",candidate=frozen["policy"]))
                chosen=read(fg)["candidate"];branch_panel(f,s,chosen,chosen["updates"],"final",100,"final_test",priority=2)
    if cost["evaluation_and_engineering"]["exact"]+cost["evaluation_and_engineering"]["reserved"]>=.75*cost["evaluation_and_engineering"]["released"] and observed:
        lim=cost["evaluation_and_engineering"];allow("evaluation_and_engineering",True,min(lim["ceiling"],lim["released"]+1048576),"native-candidates-"+str(lim["released"]))
    for f,items in passing.items():
        byseed={s:p for s,p in items}
        if len(byseed)>=2:
            allow("visual_rollouts",True,REG["physics_budgets"]["roles"]["visual_rollouts"]["max_decisions"],"oracle-confirmation-"+f)
            note("visual-"+f,dict(passed=True,family=f,parents=byseed))
    # Conditional modules only receive a named, matching gate receipt.
    from scripts.mm07.follow import conditional_jobs
    for priority,j in conditional_jobs():queue(j,priority)
    return sorted(todo,key=lambda kv:kv[0])

def serve():
    root=ROOT/"F";root.mkdir(exist_ok=True)
    lock=(root/"supervisor.lock").open("a");fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    budget.init();children={};admission=read(ROOT/"components/admission.json")["path"]
    ts=root/"queue.json";series=ROOT/"resources/timeseries.jsonl"
    if not series.exists():
        begin=read(ROOT/"identity.json")["at"]
        previous=ROOT.parent/"mm06-20261203/F/resources.jsonl"
        with series.open("a") as dest,previous.open() as old:
            for line in old:
                try:m=json.loads(line)
                except ValueError:continue
                if m["at"]>=begin:
                    dest.write(json.dumps(dict(at=m["at"],source="existing shared D54 cgroup/GPU sampler",whole_host=True,
                     used_gpu_MiB=m["gpu"]["used_MiB"],gpu_busy=m["gpu"]["busy_pct"],ram_current=m["ram_bytes"],busy_cpu=m.get("busy_cpu_cores")))+"\n")
    while True:
        budget.sweep()
        for key,(p,j,log) in list(children.items()):
            rc=p.poll()
            if rc is None:continue
            if rc or (not Path(j["out"]).exists() and not (ROOT/"STOP").exists()):
                tail=log.read_text(errors="replace")[-1800:] if log.exists() else ""
                write(ROOT/"faults"/(key+".json"),dict(at=now(),job=j,returncode=rc,detail=tail))
            children.pop(key)
        seen=live();active={j["key"] for j in seen}|set(children)
        waiting=tasks() if not (ROOT/"STOP").exists() else []
        ss=snapshot();native=sum(j["native"] for j in seen);heavy=sum(j["heavy"] for j in seen);own_pids={a["pid"] for a in seen}
        outside=sum(v>=1024 for pid,v in ss["gpu_pids"].items() if pid not in own_pids)
        # Stage-of-life aliases for initial windows are covered by their paid transaction or exact panel spec.
        for priority,j in waiting:
            key=j["name"]
            if key in active or (ROOT/"faults"/(key+".json")).exists():continue
            cp=ROOT/"components"/(j["component"]+".json")
            if not cp.exists():continue
            if native+j["native"]>15 or heavy+outside+j["heavy"]>5 or len(children)>=10:continue
            if ss["memory_current"]+j["ram"]*2**30>=.85*ss["memory_limit"] or ss["gpu_MiB"]+j["vram"]>=.85*ss["gpu_total_MiB"]:continue
            log=ROOT/"logs"/(key+".log")
            env=dict(os.environ,PYTHONPATH=admission+":"+admission+"/scripts",OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1")
            cmd=[PYTHON,"-u","-m","scripts.mm07.admit",j["component"],j["module"],key,str(j["native"]),str(j["heavy"]),str(j["ram"]),str(j["vram"]),*j["args"]]
            with log.open("ab") as fd:p=subprocess.Popen(cmd,cwd=admission,env=env,stdout=fd,stderr=fd)
            children[key]=(p,j,log);active.add(key);native+=j["native"];heavy+=j["heavy"]
        faults=sorted(p.name for p in (ROOT/"faults").glob("*.json"))
        write(ts,dict(at=now(),pid=os.getpid(),running=sorted(active),ready=[j["name"] for _,j in waiting],faults=faults,
           native_limit=18,cpu_limit=25,heavy_limit=5,no_wallclock_deadline=True,protected_gpu_processes=outside))
        with series.open("a") as f:f.write(json.dumps(ss|dict(mm07_active=sorted(active),native_reserved=native,heavy_reserved=heavy))+"\n")
        if not waiting and not children and not (ROOT/"STOP").exists() and not faults:
            write(root/"complete.json",dict(at=now(),status="registered DAG closed",budget=budget.report(),gates=[p.name for p in (ROOT/"gates").glob("*.json")],hardware_commands=0));return
        if (ROOT/"STOP").exists() and not children:return
        time.sleep(8)
if __name__=="__main__":serve()
