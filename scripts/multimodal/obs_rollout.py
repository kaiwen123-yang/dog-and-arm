"""No-takeover native rollouts under one immutable supervised package and analytic low."""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import time
import numpy as np
import torch
from scripts.multimodal.mm03_c_native import send,receive
from scripts.multimodal.mm03_a_train import save
from scripts.multimodal.mm05_native import read_snapshot
from scripts.multimodal.mm05_common import read,write,digest,signature,REPO
from scripts.multimodal.mm05_policy import precision
from scripts.multimodal.obs_actor import Online,METHOD_NAMES
from scripts.multimodal.obs_budget import result_root,guard,attempt,settle,directory
from scripts.multimodal.obs_native import draw

class Pool:
    def __init__(self,root,n):
        cmd=[str(REPO/".venv/bin/python"),"-u","-m","scripts.multimodal.obs_rollout_worker",str(root)]
        self.procs=[subprocess.Popen(cmd,cwd=REPO,stdin=subprocess.PIPE,stdout=subprocess.PIPE) for _ in range(n)]
        self.wait_s=0.
    def rpc(self,msg):
        t=time.perf_counter()
        for k,v in msg.items():send(self.procs[k].stdin,v)
        ans={k:receive(self.procs[k].stdout) for k in msg};self.wait_s+=time.perf_counter()-t
        return ans
    def close(self):
        for p in self.procs:
            if p.poll() is None:
                try:send(p.stdin,None)
                except BrokenPipeError:pass
        for p in self.procs:p.stdin.close();p.stdout.close();p.wait()

def first(root,r,dest,policy,sha,method,seed):
    if method!="V-ANA" or not (r["success"] and r["origin"]=="frame0" and r["ordered_event_count"]==12 and r["teacher_steps"]==0):return
    base=root/"F/first-success"
    with guard(base/"capture.lock"):
        if (base/"source.json").exists():return
        dest=Path(dest);f=base/"deploy.pt";shutil.copy2(policy,f)
        if digest(f)!=sha or not (dest/"episode/qpos.npy").is_file():raise ValueError("Incomplete first visual success")
        write(base/"source.json",dict(method=method,display=METHOD_NAMES[method],seed=seed,policy=str(f),checkpoint=str(f),sha256=sha,
             episode=str(dest/"episode"),case=str(dest/"result.json"),draw=r["draw"],source_role=r["role"],role=r["role"],
             side=r["side"],goal=r["goal"],scene=r["scene"],origin="frame0",teacher_takeover=False))

def prefix(agent,k,job,snap,policy_sha):
    agent.begin(k,job)
    side=Path(snap).with_name("settled-policy.pt")
    if side.exists():
        p=torch.load(side,map_location="cpu",weights_only=False)
        if p["policy_sha"]==policy_sha and p["snapshot_sha"]==digest(snap):
            st=p["state"];agent.states[k]=st|dict(hidden=st["hidden"].to(agent.device));return
    state=read_snapshot(snap);arr=state["arrays"];n=state["world"]["tick"]
    for t in range(n):
        idx=arr["image_index"][t]
        img=None
        if t==0 or idx!=arr["image_index"][t-1]:img=tuple(arr[s][idx] for s in ("rgb","depth","depth_valid"))
        o=dict(p=arr["proprio"][t],prev=arr["action_clipped"][t-1] if t else np.zeros(23,"f"),executor=arr["executor"][t],
               time=arr["t"][t],image_t=arr["image_t"][idx],image=img)
        if agent.method=="O-ANA":o["oracle"]=arr["oracle"][t]
        agent.act({k:o})

def run(root,policy,cases,out,workers,category,role,cap_decisions=None):
    root=result_root(root);out=Path(out).resolve();policy=Path(policy).resolve()
    if not out.is_relative_to(root):raise ValueError("Case receipts outside OBS output")
    if not 1<=workers<=18:raise ValueError("Invalid native pool")
    with guard(out/"collection.lock"):
        if (out/"complete.json").exists():return read(out/"complete.json")
        precision();sha=digest(policy);agent=Online(policy);method=agent.method;seed=agent.meta["seed"]
        if method=="V-ANA":
            from scripts.multimodal.obs_suffix_camera import match
            cases=[match(root,c,agent.spec["resolution"]) for c in cases]
        if len(cases)>128 and category=="dagger":raise ValueError("Unregistered DAgger attempt count")
        spec_sha=signature([sha,cases,role,category,cap_decisions]);ledger=out/"manifest.json"
        if ledger.exists() and read(ledger)["sha"]!=spec_sha:raise ValueError("Collection identity changed")
        if not ledger.exists():write(ledger,dict(sha=spec_sha,policy=str(policy),policy_sha=sha,cases=cases,role=role,method=method,seed=seed))
        # The native writer commits the episode atomically before the small case receipt.
        # Recover that proven terminal between the two renames without integrating it again.
        for i in range(len(cases)):
            dest=out/f"{i:04d}";meta=dest/"episode/metadata.json"
            if meta.exists() and not (dest/"result.json").exists():
                saved=read(meta);row=saved["case_result"]
                if (not row["terminated"] and not row["truncated"]) or row["method"]!=method:
                    raise ValueError("Invalid persisted native terminal")
                n=np.load(dest/"episode/substeps.npy",mmap_mode="r")
                if len(n)<row["paid_decisions"] or int(n[-row["paid_decisions"]:].sum())!=row["paid_substeps"]:
                    raise ValueError("Persisted case does not reconcile with its actual paid suffix")
                write(dest/"result.json",row|dict(labels=saved["bc_labels"],frames=saved["frames"],io_s=None,
                    wall_s=saved["episode_wall_s"],recovered_from_atomic_episode=True))
        completed={i:read(out/f"{i:04d}/result.json") for i in range(len(cases)) if (out/f"{i:04d}/result.json").exists()}
        restore=out/"resume.pt";cp=torch.load(restore,map_location="cpu",weights_only=False) if restore.exists() else None
        if cp and cp["spec_sha"]!=spec_sha:raise ValueError("Resume specification mismatch")
        requested_resume=set(cp["active"]) if cp else set()
        # A saved read-ahead reservation alone cannot authorize duplicating a partially executed case.
        for i,case in enumerate(cases):
            reserve=directory(root,category,str(out/f"{i:04d}"))/"started.json"
            if reserve.exists() and i not in completed and i not in requested_resume:
                raise RuntimeError(f"Unreconciled reserved native attempt {i} at {out}")
        inflight=out/"stepping.json"
        if cp and inflight.exists() and read(inflight)["generation"]>cp["generation"]:
            unclosed=[i for i in read(inflight)["cases"] if i not in completed]
            if unclosed:raise RuntimeError(f"Unreconciled physical window for {unclosed}; see {inflight}")
        pool=Pool(root,workers);obs={};tasks={};progress={};generation=cp["generation"] if cp else 0;oldtt=0.;timing=dict(batch_policy_s=0.,checkpoint_s=0.,io_s=0.)
        def case_dir(i):return out/f"{i:04d}"
        def suffix(count):
            return "restored_suffix" if cases[count].get("snapshot") else "frame0"
        def commit_row(i,r):
            dest=case_dir(i);origin=suffix(i)
            if not r.get("actor_sha"):
                r=dict(r,actor_sha=sha,policy=str(policy),policy_seed=seed,method_name=METHOD_NAMES[method],
                       upstream_origin=cases[i].get("origin",origin),teacher_takeover_suffix=0,
                       pure_frame0_success=bool(r["success"] and r["origin"]=="frame0" and r["teacher_steps"]==0 and r["ordered_event_count"]==12))
                write(dest/"result.json",r)
            settle(root,category,str(dest),r["paid_substeps"],r["paid_decisions"],success=bool(r["success"]),origin=r["origin"])
            first(root,r,dest,policy,sha,method,seed);completed[i]=r
        try:
            for i,r in list(completed.items()):commit_row(i,r)
            waiting=[i for i in range(len(cases)) if i not in completed and i not in requested_resume]
            if cp:
                active=[i for i in requested_resume if i not in completed]
                agent.restore(cp["policy"]);generation=cp["generation"]
                if active and max(cp["active"][i]["slot"] for i in active)>=workers:raise ValueError("Cannot drop live native lane on collection resume")
                for i in active:
                    rec=cp["active"][i];k=rec["slot"];tasks[k]=i;progress[i]=rec["decisions"]
                    obs[k]=pool.rpc({k:("reset",rec["job"],rec["path"],False)})[k]
            def used():return sum(r["paid_decisions"] for r in completed.values())+sum(progress.values())
            def job(i):
                j=dict(cases[i]["job"]);j.update(method=method,role=role)
                if j["split"]=="train" and category=="development":raise ValueError("Training draw entered development")
                return j
            def fill():
                room=(cap_decisions-used()) if cap_decisions is not None else workers
                keys=[k for k in range(workers) if k not in tasks][:max(0,room)]
                reset={}
                for k in keys:
                    if not waiting:break
                    i=waiting.pop(0);dest=case_dir(i);j=job(i);pt=cases[i].get("snapshot")
                    attempt(root,category,str(dest),100000)
                    write(dest/"started.json",dict(draw=j,snapshot=pt,origin=suffix(i),checkpoint=str(policy),sha256=sha))
                    if pt:prefix(agent,k,j,pt,sha)
                    else:agent.begin(k,j)
                    tasks[k]=i;progress[i]=0;reset[k]=("reset",j,pt,bool(pt))
                obs.update(pool.rpc(reset))
            def checkpoint():
                nonlocal generation
                generation+=1;state={};t=time.perf_counter()
                # Alternate files so the previous atomic generation remains readable while capturing.
                paths={k:str(out/f"active/{k}-{generation%2}.pkl.zst") for k in tasks}
                pool.rpc({k:("snapshot",p) for k,p in paths.items()})
                for k,i in tasks.items():
                    state[i]=dict(slot=k,path=paths[k],job=job(i),decisions=progress[i])
                save(restore,dict(generation=generation,active=state,policy=agent.capture(),spec_sha=spec_sha,unconsumed=[]))
                timing["checkpoint_s"]+=time.perf_counter()-t
                write(out/"progress.json",dict(committed_decisions=used(),completed_cases=len(completed),active_cases=len(state),
                    capture_generation=generation,cap=cap_decisions,policy_sha=sha,timing=timing))
            fill()
            if tasks:checkpoint()
            interval=0
            while tasks:
                if interval==0:write(inflight,dict(generation=generation+1,cases=list(tasks.values()),max_live_decisions=workers*256))
                room=(cap_decisions-used()) if cap_decisions is not None else workers
                keys=list(tasks)[:max(0,room)]
                now=time.perf_counter();cmd=agent.act({k:obs[k] for k in keys}) if keys else {}
                timing["batch_policy_s"]+=time.perf_counter()-now
                nxt=pool.rpc({k:("step",v) for k,v in cmd.items()})
                for k,o in nxt.items():
                    i=tasks[k];progress[i]+=1;obs[k]=o
                    if o["phase"]>=2 and not o["done"] and suffix(i)=="frame0":
                        dest=case_dir(i);file=dest/"settled.pkl.zst"
                        if not file.exists():
                            pool.rpc({k:("snapshot",str(file))})
                            save(dest/"settled-policy.pt",dict(policy_sha=sha,snapshot_sha=digest(file),state=agent.capture()[k],boundary="before_current_observation"))
                exhausted=cap_decisions is not None and used()>=cap_decisions
                end={k:("finish",str(case_dir(i)),not obs[k]["done"]) for k,i in tasks.items()
                     if obs[k]["done"] or exhausted or progress[i]>=10000}
                for k,r in pool.rpc(end).items():
                    i=tasks.pop(k);progress.pop(i);obs.pop(k);agent.states.pop(k,None);commit_row(i,r)
                interval+=1
                if end or interval>=256:
                    # Close a boundary before admitting the next registered physical draw.
                    checkpoint()
                    if not exhausted and waiting:
                        fill();checkpoint()
                    interval=0
                if not tasks and waiting and not exhausted:fill();checkpoint();interval=0
            rows=[completed[i] for i in sorted(completed)]
            result=dict(method=method,method_name=METHOD_NAMES[method],seed=seed,role=role,policy=str(policy),policy_sha=sha,
                attempts=len(rows),cases=[str(case_dir(i)/"result.json") for i in sorted(completed)],student_decisions=sum(r["paid_decisions"] for r in rows),
                native_substeps=sum(r["paid_substeps"] for r in rows),success=sum(r["success"] for r in rows),full_frame0=sum(r["pure_frame0_success"] for r in rows),
                events=sum(r["ordered_event_count"] for r in rows),settled=sum(r["ordered_event_count"]>=2 for r in rows),queries=sum(r["paid_decisions"] for r in rows),
                actual_teacher_interventions=0,attempt_cap=len(cases),decision_cap=cap_decisions,native_IPC_wait_s=pool.wait_s,timing=timing)
            write(out/"complete.json",result);return result
        finally:pool.close()

def dagger(root,m,s,r,n):
    root=result_root(root);prior=root/f"C/{m}/{s}/r{r-1}/deploy.pt";actor=torch.load(prior,map_location="cpu",weights_only=False)
    if m=="V-ANA":
        from scripts.multimodal.obs_actor import sensor
        if sensor(m,root,s,r)!=actor["spec"]:raise ValueError("DAgger visual admission changed")
    look=read(root/"A/selection.json").get("selected") or "baseline";size=actor["spec"].get("resolution",128)
    base=100000+int(m=="V-ANA")*1000000+(s-1701)*100000+r*1000
    cases=[]
    for i in range(128):
        j=draw("train",base+i);j.update(look=look,size=size);cases.append(dict(job=j,origin="frame0"))
    return run(root,prior,cases,root/f"C/{m}/{s}/r{r}/dagger",n,"dagger","dagger",262144)

if __name__=="__main__":
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest="op",required=True)
    d=sub.add_parser("dagger");d.add_argument("--seed",required=True,type=int,choices=(1701,1702,1703))
    d.add_argument("--round",required=True,type=int,choices=range(1,5));d.add_argument("--method",required=True,choices=("V-ANA","O-ANA"))
    s=sub.add_parser("suite");s.add_argument("--spec",required=True,type=Path);s.add_argument("--out",required=True,type=Path)
    s.add_argument("--policy",required=True,type=Path);s.add_argument("--category",required=True,choices=("development","conditional","frozen","reload"))
    for item in (s,d):
        item.add_argument("--root",required=True,type=Path);item.add_argument("--workers",default=6,type=int)
    a=p.parse_args()
    if a.op=="dagger":dagger(a.root,a.method,a.seed,a.round,a.workers)
    else:
        spec=read(a.spec);run(a.root,a.policy,spec["cases"],a.out,a.workers,a.category,spec["role"])

