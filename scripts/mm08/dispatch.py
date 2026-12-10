"""Never count queued reservations as live physics. Reconcile orphaned workers by birth time."""
import sys,signal,subprocess,collections,traceback
from scripts.mm08.runtime import *
from scripts.mm08.io8 import *

SLOTS={"L1":4,"L2":3,"L3":2,"L4_L5_shared":9,"L5_closed":2,"L6":0,"evaluation":2}
def choose_roles(pending,limits,faults):
    # First lend excess slots to the qualification/recovery queue. Once it
    # drains, capture may use the remaining cores. Still reserve the GPU.
    ready=[]
    for role,jobs in pending.items():
        if not jobs:continue
        prefix=jobs[0]["name"].split("-")[0]+"-"
        if sum(k.startswith(prefix) for k in faults)>=3:continue
        ready.append(role)
    quota={**SLOTS,"L2":8,"L4_L5_shared":14,"L3":6,"evaluation":4,"pulse":3}
    first=[k for k in ready if limits[k]<quota.get(k,1)]
    choices=first or [k for k in ready if k in ("L2","L4_L5_shared","L3","evaluation")]
    return sorted(choices,key=lambda k:limits[k]/max(1,quota.get(k,1)))

def main():
    with mutex(R/"dispatcher.lock",False):
        recover()
        active={};pending=collections.defaultdict(list);plans=set();finished=set();faults={};counter={};children={}
        def load():
            for p in sorted((R/"plans").glob("*.json")):
                if p.name in plans:continue
                plans.add(p.name)
                for job in read(p):
                    k=job["name"];out=R/"cases"/k
                    if (out/"result.json").exists():finished.add(k);continue
                    if (out/"lease.json").is_file():
                        lease=read(out/"lease.json")
                        if live(lease):active[k]=lease;continue
                    if (out/"fault.json").is_file():faults[k]=read(out/"fault.json");continue
                    pending[job.get("lane",job["role"])].append(job)
        load()
        cores=sorted(os.sched_getaffinity(0))[:min(22,int((CG/"cpu.max").read_text().split()[0])//100000-3)]
        last={};turn=0;start_at=time.time();last_sample=0.;last_gpu=0.;g=None;no_change={}
        while True:
            load();turn+=1;stats={};lost=[]
            for k,x in list(active.items()):
                ch=children.get(k);out=R/"cases"/k
                if ch:ch.poll()
                if not live(x):
                    del active[k];children.pop(k,None)
                    if (out/"result.json").is_file():
                        finished.add(k)
                        r=read(out/"result.json")
                        append(R/"queue/completions.jsonl",dict(at=now(),name=k,role=r["role"],paid=r["paid"],steps=r["substeps"],elapsed=r["elapsed_s"],events=r["events"]))
                    else:
                        recover()
                        msg=(R/"logs"/(k+".log")).read_text(errors="replace")[-1200:]
                        tries=x.get("attempt",0)
                        if tries<1 and not ("Traceback" in msg or "OverflowError" in msg):
                            pending[x["role"]].append(x["job"]|{"retry":tries+1})
                        else:
                            faults[k]=dict(at=now(),exit=ch.returncode if ch else None,reason=msg)
                            write(out/"fault.json",faults[k])
                    continue
                progress=read(out/"progress.json") if (out/"progress.json").is_file() else {}
                val=progress.get("steps",-1)
                if val!=last.get(k):
                    counter[k]=0;no_change[k]=time.monotonic()
                elif time.monotonic()-no_change[k]>=4*(counter.get(k,0)+1):
                    counter[k]=counter.get(k,0)+1
                if counter.get(k)==3:
                    counter[k]=4
                    detail=proc(x["pid"])
                    append(R/"queue/stalls.jsonl",dict(at=now(),name=k,process=detail,progress=progress,pressure=memory(),budget=read(R/"ledger/budget.json")["active"].get(k)))
                    if val>=0 and live(x) and int(Path(f"/proc/{x['pid']}/status").read_text().split("SigCgt:")[1].split()[0],16)&(1<<(signal.SIGUSR1-1)):
                        os.kill(x["pid"],signal.SIGUSR1)
                last[k]=val
                stats[k]=dict(state="diagnosing" if counter.get(k,0)>=3 else ("running" if val>0 else "reserved"),physics=val,decisions=progress.get("decisions",0),phase=progress.get("phase"),cpu=x["cpu"],pid=x["pid"],born=x["born"],process=proc(x["pid"]))
            m=memory();why={};reserved=0
            if g is None or time.monotonic()-last_gpu>=3:
                g=gpu();last_gpu=time.monotonic()
            # Limit new admissions, never evict a worker for being slow.
            cap=len(cores)
            if g["free_MiB"]<8192 or m["full10"]>=.5:cap=min(cap,16)
            if (R/"queue/limits.json").is_file():
                cap=min(cap,max(1,int(read(R/"queue/limits.json")["max_workers"])))
            seats=[c for c in cores if not any(x["cpu"]==c for x in active.values())]
            limits=collections.Counter(z["role"] for z in active.values())
            online=0
            if not (R/"STOP").exists():
                for cpu in seats:
                    if online>=4 or len(active)>=cap:break
                    ready=choose_roles(pending,limits,faults)
                    if not ready:break
                    chosen=None
                    for role in ready:
                        need=(2.3 if role=="L5_closed" else 1.25)*G
                        ok,load_est,credit=admit(m,int(need+reserved))
                        if not ok:why[role]=f"memory, PSI {m['full10']} projected {load_est} credit {credit}";continue
                        if shutil.disk_usage(R).free<25*G:why[role]="low disk";continue
                        if (role=="L5_closed" or pending[role][0].get("mode")=="capture" or pending[role][0]["name"].startswith("view-")) and g["free_MiB"]<4096+384*online:why[role]="EGL reserve";continue
                        chosen=role;reserved+=need;break
                    if not chosen:break
                    job=pending[chosen].pop(0);k=job["name"];attempt=job.pop("retry",0)
                    dest=R/"cases"/k;dest.mkdir(exist_ok=True,parents=True)
                    with (R/"logs"/(k+".log")).open("ab") as out:
                        ch=subprocess.Popen(["taskset","-c",str(cpu),sys.executable,"-u","-m","scripts.mm08.physical",json.dumps(job)],stdout=out,stderr=subprocess.STDOUT,start_new_session=True)
                    x=dict(job=job,role=chosen,pid=ch.pid,born=start(ch.pid),cpu=cpu,at=now(),attempt=attempt)
                    write(dest/"lease.json",x);active[k]=x;children[k]=ch
                    stats[k]=dict(state="reserved",pid=x["pid"],cpu=cpu,physics=0)
                    limits[chosen]+=1;online+=1
            b=read(R/"ledger/budget.json")
            q=dict(**identity(),max_workers=cap,working=sum(v["state"]=="running" for v in stats.values()),
                   reserved=sum(v["state"]=="reserved" for v in stats.values()),diagnosing=sum(v["state"]=="diagnosing" for v in stats.values()),pending={k:len(v) for k,v in pending.items()},waiting=why,running=stats,done=len(finished),faults=list(faults),memory=m,gpu=g,free=shutil.disk_usage(R).free,
                   paid=b["roles"],cpu_usec=ints(CG/"cpu.stat")["usage_usec"],epoch=time.time(),plans=sorted(plans))
            write(R/"queue/live.json",q)
            if time.monotonic()-last_sample>=10:
                append(R/"queue/resources.jsonl",q)
                last_sample=time.monotonic()
            if not active and ((R/"STOP").exists() or not any(pending.values())):return
            time.sleep(.8 if active else 4)
if __name__=="__main__":main()
