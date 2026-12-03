"""Native student transitions with exact same-boundary actor, executor, low and judge telemetry."""
from pathlib import Path
from copy import deepcopy
import os
import fcntl
import time
import numpy as np
import torch
from scripts.multimodal.mm04_de import instruction
from scripts.multimodal.mm05_common import TASKS,TRAIN,read,write,digest,SCALE,signature
from scripts.multimodal.mm05_snapshot_codec import delta_path
from scripts.multimodal.mm06_reward import ROOT,OLD,reward

STAGE=(0,0,1,1,2,2,3,3,3,4,5,5)

@torch.no_grad()
def act(group,features,keys,actor,noise=None):
    subset={k:features[k] for k in keys}
    if group.actor is actor and noise is None:return subset
    size=group.dim
    states=np.zeros((16,size),"f")
    for k in keys:states[k]=features[k]["state"]
    z=actor(torch.as_tensor(states,device=group.device)).cpu().numpy()
    if noise is not None:
        for k in keys:z[k]+=noise[k]
    return group.action_for(subset,{k:z[k] for k in keys})

def curriculum(folder,seed,block):
    record=folder/"starts.json"
    if record.exists():return read(record)["points"]
    points=read(OLD/"D/bank/ready.json")["points"]
    prepared=[]
    for p in points:
        phase=p["actual_phase"]
        if not 0<phase<12 or p["scene"] not in TRAIN:continue
        prepared.append(p|dict(phase_group=STAGE[phase],source="old_teacher_boundary"))
    for b in range(1,block):
        f=ROOT/f"D/main/M06-CUR/{seed}/block{b}/student-prefixes.json"
        if f.exists():
            for p in read(f)["points"]:
                if p["scene"] not in TRAIN or p["source"]!="frozen_student_prefix":raise ValueError("Foreign student prefix")
                prepared.append(p)
    if not prepared:raise ValueError("No valid causal history for MM06 curriculum")
    write(record,dict(points=prepared,old_abi="explicit initialization from actual command histories; new MM06 ABI required for interrupt recovery",
                      student_entries=sum(p["source"]=="frozen_student_prefix" for p in prepared)))
    return prepared

def point_order(points,count):
    own=[p for p in points if p["source"]=="frozen_student_prefix"]
    candidates=own if own and count%3==2 else [p for p in points if p["source"]!="frozen_student_prefix"]
    cells={}
    for p in candidates:cells.setdefault((p["phase_group"],p["scene"],p["side"],p["goal"]),[]).append(p)
    # Backwards from the final stage, visiting every available scene/task/group before repetition.
    keys=sorted(cells,reverse=True);i=count//3 if candidates is own else count-(count//3 if own else 0)
    group=cells[keys[i%len(keys)]]
    seq=sorted(group,key=lambda p:p["tick"],reverse=True)
    return seq[(i//len(keys))%len(seq)]

def cached_prefix(group,k,point,common_sha):
    # Only raw history through the previous exposure is cached; current policy/teacher action
    # and the newly observed boundary are computed afresh on every native start.
    src=Path(point["path"]);stat=src.stat()
    ident=signature([common_sha,str(src),stat.st_size,stat.st_mtime_ns,point["tick"],k])
    d=ROOT/"D/prefix-cache"/common_sha[:16];d.mkdir(exist_ok=True,parents=True)
    file=d/(ident+".pt")
    fields=("hist","prev","fresh","last_t","text","visual","hidden","previous_dt")
    with (d/(ident+".lock")).open("a") as lk:
        fcntl.flock(lk,fcntl.LOCK_EX)
        if file.exists():
            data=torch.load(file,map_location="cpu",weights_only=False)
            for key in fields:
                deck=getattr(group,key);index=(slice(None),k) if key=="hidden" else k
                if torch.is_tensor(deck):deck[index].copy_(data[key])
                else:deck[index]=data[key]
            return
        group.replay_prefix(k,point)
        values={}
        for key in fields:
            deck=getattr(group,key);index=(slice(None),k) if key=="hidden" else k
            item=deck[index];values[key]=item.detach().cpu().clone() if torch.is_tensor(item) else item.copy()
        from scripts.multimodal.mm03_a_train import save
        save(file,values)

class Sampler:
    def __init__(self,group,pool,seed,method,block,folder,previous=None):
        self.g,self.pool,self.seed,self.method,self.block,self.folder=group,pool,seed,method,block,folder
        self.rng=np.random.default_rng(seed+531);self.width=len(pool.procs)
        self.course="CUR" in method;self.points=curriculum(folder,seed,block) if self.course else []
        self.common_sha=digest(ROOT/f"H06-common/{seed}/best.pt")
        self.serial=0;self.counts=[0,0];self.jobs={};self.obs={};self.feat={};self.paths={}
        self.timing={k:0. for k in ("native_step_s","render_observe_s","policy_inference_and_copies_s","checkpoint_native_s","prefix_decode_reencode_s","shard_write_s")}
        if previous:self.restore(previous)
    def fill(self,slots,behavior,sha):
        reset={}
        for k in slots:
            late=self.course and k%2==1;n=self.counts[int(late)];self.counts[int(late)]+=1
            p=point_order(self.points,n) if late else None
            side,goal=TASKS[n%4];scene=TRAIN[(n//4+self.seed-1701)%3]
            if p:scene,side,goal=p["scene"],p["side"],int(p["goal"])
            j=dict(id=f"ep{self.serial:08d}",side=side,goal=goal,scene=scene,role="train",method=self.method,
                origin=p["source"] if p else "frame0",prefix_ticks=p["tick"] if p else 0,
                starting_group=p["phase_group"] if p else None,starting_event_count=p["actual_phase"] if p else 0,
                checkpoint=str(behavior),sha=sha,rng_seed=self.seed+1+self.serial)
            self.serial+=1;self.jobs[k]=dict(job=j,point=p,versions=[])
            reset[k]=("reset",j,p["path"]) if p else ("reset",j)
        if not reset:return
        self.pool.submit(reset)
        for k in reset:
            job=self.jobs[k]["job"];self.g.reset({k:instruction(job["side"],job["goal"])})
            if self.jobs[k]["point"]:
                t=time.perf_counter();cached_prefix(self.g,k,self.jobs[k]["point"],self.common_sha);self.timing["prefix_decode_reencode_s"]+=time.perf_counter()-t
        o=self.pool.receive(reset);self.obs.update(o);self.feat.update(self.g.observe(o))
    def pack(self):
        return dict(rng=self.rng.bit_generator.state,group=self.g.capture(),width=self.width,serial=self.serial,starts=self.counts,
            jobs=deepcopy(self.jobs),obs=deepcopy(self.obs),features=deepcopy(self.feat),paths=self.paths.copy())
    def restore(self,p):
        if any(k>=6 for k in p["obs"]):raise ValueError("Unexpected lane ID")
        self.rng.bit_generator.state=p["rng"];self.g.restore(p["group"]);self.serial=p["serial"];self.counts=p["starts"]
        self.jobs=p["jobs"];self.paths=p["paths"];o=self.pool.rpc({k:("resume",v) for k,v in self.paths.items() if k<self.width})
        for k,v in o.items():
            for f in ("p","prev","priv","steps"):
                if not np.array_equal(v[f],p["obs"][k][f]):raise ValueError(f"Native resume drift at {k}/{f}")
        self.obs=p["obs"];self.feat=p["features"]
    def collect(self,dest,behavior,actor,end_block=False):
        sha=digest(behavior);rows=[];cases=[]
        quotas={}
        groups=([list(range(0,self.width,2)),list(range(1,self.width,2))] if self.course else [list(range(self.width))])
        for lanes in groups:
            total=256//len(groups)
            for i,k in enumerate(lanes):quotas[k]=total//len(lanes)+int(i<total%len(lanes))
        while any(quotas.values()):
            keys=[k for k in quotas if quotas[k]]
            self.fill([k for k in keys if k not in self.obs],behavior,sha)
            noise={k:self.rng.normal(0.,.035,9).astype("f") for k in keys} if self.method!="M06-BC" else None
            ts=time.perf_counter();pred=act(self.g,self.feat,keys,actor,noise)
            self.timing["policy_inference_and_copies_s"]+=time.perf_counter()-ts
            successor=self.pool.rpc({k:("step",pred[k]["action"]) for k in keys})
            ts=time.perf_counter();feats=self.g.observe(successor);self.timing["policy_inference_and_copies_s"]+=time.perf_counter()-ts
            endings={}
            for k in keys:
                a=pred[k];b=feats[k];o=self.obs[k];n=successor[k];job=self.jobs[k]["job"];hist=self.jobs[k]["versions"]
                if not hist or hist[-1][1]!=str(behavior):hist.append((int(o["steps"]),str(behavior)))
                quotas[k]-=1;trunc=bool(end_block and not quotas[k] and not n["done"]);steps=n["steps"]-o["steps"]
                val,disc,terms=reward(o,n);label=np.asarray(o.get("expert",np.zeros(9)),np.float32)/SCALE
                ctrl=np.zeros((10,23),"f");ctrl[:steps]=n["applied_ctrl"]
                risk=np.zeros((10,8),"f");risk[:steps]=n["risk_substeps"]
                st=a["state"];self.timing["native_step_s"]+=n["native_step_s"];self.timing["render_observe_s"]+=n["render_observe_s"]
                rows.append(dict(state=st,next=b["state"],priv=o["priv"],next_priv=n["priv"],low_features150=a["low_features150"],
                    next_low_features150=b["low_features150"],act=a["act"],proposal=a["proposal"],high_request_raw=a["high_request_raw"],
                    applied_high_si=a["applied_high_si"],executor=a["executor"],constraint_relaxation=a["constraint_relaxation"],
                    projection_conflict=a["conflict"],q=o["p"][:23],qd=o["p"][23:46],previous_command=o["prev"],
                    last_reference=self.g.prev[k,-2,16:22].copy(),reference_velocity=(self.g.prev[k,-2,16:22]-self.g.prev[k,-3,16:22])/.02,
                    physical_action_normalized=a["action"],physical_action_applied=n["physical_action_applied"],solved_ctrl=ctrl,
                    reward=val,discount=disc,reward_terms=terms,risk_substeps=risk,phase=o["phase"],next_phase=n["phase"],substeps=steps,
                    dt=.002*steps,terminated=n["done"],truncated=trunc,valid=o.get("expert_valid",False),teacher_proposal=label,
                    teacher_applied=np.clip(label,st[-18:-9],st[-9:]),origin=job["origin"],episode_id=job["id"],scene=job["scene"],
                    side=job["side"],goal=job["goal"],lane=k,absolute_tick=int(n["tick"]),source="student"))
                if trunc or n["done"]:
                    path=self.folder/"episodes"/job["id"];endings[k]=("finish",str(path),job["origin"]=="frame0" or n["phase"]>job["starting_event_count"],trunc)
                else:self.obs[k]=n;self.feat[k]=b
            for k,r in self.pool.rpc(endings).items():
                path=Path(endings[k][1]);write(path/"behavior.json",dict(versions=self.jobs[k]["versions"],exploration=self.method!="M06-BC",seed=self.seed))
                if r["success"] and r["origin"]=="frame0":
                    from scripts.multimodal.mm06_eval import first
                    first(r,path,behavior,self.method,self.seed)
                cases.append(str(path/"result.json"))
                for store in (self.obs,self.feat,self.jobs,self.paths):store.pop(k,None)
        values={k:np.asarray([r[k] for r in rows]) for k in rows[0]}
        ts=time.perf_counter()
        with (dest/"rows.part").open("wb") as f:np.savez_compressed(f,**values)
        (dest/"rows.part").replace(dest/"rows.npz");self.timing["shard_write_s"]+=time.perf_counter()-ts
        ts=time.perf_counter()
        for k in self.obs:
            if k<self.width:self.paths[k]=str(delta_path(dest,k))
        self.pool.rpc({k:("capture",path) for k,path in self.paths.items() if k<self.width})
        parked_truncations=0
        if end_block:
            # A temporarily parked sixth world has a genuine recorded successor. Close it
            # without integrating another step or losing its bootstrap at this external cut.
            for k in sorted(list(self.paths)):
                if k<self.width:continue
                if 0 in self.jobs:raise ValueError("Active worlds must close before un-parking")
                self.pool.rpc({0:("resume",self.paths[k])})
                run=self.jobs[k];loc=self.folder/"episodes"/run["job"]["id"]
                self.pool.rpc({0:("finish",str(loc),True,True)})
                write(loc/"behavior.json",dict(versions=run["versions"],exploration=self.method!="M06-BC",seed=self.seed))
                write(loc/"external-truncation.json",dict(last_native_snapshot=self.paths[k],
                    boundary_substep=self.obs[k]["steps"],bootstrap_preserved=True))
                parked_truncations+=1;cases.append(str(loc/"result.json"))
                for store in (self.obs,self.feat,self.jobs,self.paths):store.pop(k,None)
        self.timing["checkpoint_native_s"]+=time.perf_counter()-ts
        return dict(students=len(rows),substeps=int(values["substeps"].sum()),frame0=int(np.sum(values["origin"]=="frame0")),cases=cases,
            true_terminals=int(values["terminated"].sum()),truncated=int(values["truncated"].sum())+parked_truncations,
            short_terminals=int(np.sum(values["terminated"]&(values["substeps"]<10))))

