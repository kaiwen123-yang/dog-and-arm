"""A learner owns multiple native worlds; only real successor decisions earn update credit."""
from copy import deepcopy
import os
from pathlib import Path
import numpy as np
import torch
from scripts.multimodal.mm04_de import instruction
from scripts.multimodal.mm05_common import *
from scripts.multimodal.mm05_data import raw_obs
from scripts.multimodal.mm05_q import row
from scripts.multimodal.mm05_cases import on_success
from scripts.multimodal.mm05_replay import shard


def prefix(group,k,point):
    from scripts.multimodal.mm05_prefix_cache import cached_prefix
    return cached_prefix(group,k,point,_uncached_prefix)


def _uncached_prefix(group,k,point):
    """Reconstruct recurrent state from the identical raw causal prefix, without integrating physics."""
    ep=Path(point["path"]).parent/"episode"
    n=point["tick"]
    if n==0:return
    if point.get("raw_snapshot_prefix"):
        from scripts.multimodal.mm05_native import read_snapshot
        a=read_snapshot(point["path"])["arrays"]
        args={x:a[x] for x in "proprio t image_index image_t rgb depth depth_valid".split()}
        args["previous_action"]=[np.zeros(23,np.float32),*a["action_clipped"]]
    else:
        args={x:np.load(ep/(x+".npy"),mmap_mode="r") for x in
              "proprio previous_action t image_index image_t rgb depth depth_valid".split()}
    # A feed-forward ten-frame model has no earlier state except its cached exposure.
    begin=0 if group.adapter or group.belief or group.observer is not None else max(n-10,0)
    for j in range(begin,n):
        o=raw_obs(args,j)
        if j==begin and o["image"] is None:
            ix=args["image_index"][j];o["image"]=tuple(args[x][ix] for x in ("rgb","depth","depth_valid"))
        group.observe({k:o})


@torch.no_grad()
def act(group,features,keys,rng,explore,actor):
    if group.fixed is not None and actor is not None:
        return group.fixed.act(features,keys,rng,explore,actor)
    n=np.zeros((16,9),np.float32);s=np.zeros((16,group.dim),np.float32);b=np.zeros((16,9),np.float32)
    for k in keys:
        s[k]=features[k]["state"];b[k]=features[k]["base"]
        if explore:n[k]=rng.normal(0,.035,size=9)
    dev=group.device
    base=torch.as_tensor(b,device=dev);state=torch.as_tensor(s,device=dev)
    correction=actor(state) if actor is not None else torch.zeros_like(base)
    raw=base+(correction+torch.as_tensor(n,device=dev)).clamp(-.25,.25)
    a=raw.clamp(-1,1);hi=a*group.scale
    h,p=torch.as_tensor(group.hist,device=dev),torch.as_tensor(group.prev,device=dev)
    phys=torch.cat((group.low(h,p,hi[:,:2]),hi[:,2:]),1).clamp(-1,1)
    v=torch.cat((raw*group.scale,a,phys),1).cpu().numpy()
    return {k:features[k]|dict(high_request_raw=v[k,:9],act=v[k,9:18],action=v[k,18:]) for k in keys}


def curriculum(seed,block):
    import fcntl
    base=ROOT/f"D/shared-curriculum/{seed}";base.mkdir(exist_ok=True,parents=True)
    path=base/f"block{block}.json"
    with (base/"selection.lock").open("a") as guard:
        fcntl.flock(guard,fcntl.LOCK_EX)
        if path.exists():return read(path)
        points=read(ROOT/"D/bank/ready.json")["points"]
        extra=ROOT/"E/withdrawal/ready.json"
        if extra.exists():points.extend(p for p in read(extra)["points"] if p["seed"]==seed)
        # Both late forks use the same observed control outcomes and immutable start queue.
        rates={}
        if block>1:
            parent=ROOT/f"D/main/M05-CUR/{seed}/block{min(block-1,2)}/episodes"
            for case in parent.glob("*/result.json"):
                row=read(case);key=str(row.get("starting_group"))
                if row["origin"]=="frame0" or row["truncated"] or key=="None":continue
                done,total=rates.get(key,(0,0))
                rates[key]=(done+int(row["ordered_event_count"]>row["starting_event_count"]),total+1)
        record=dict(points=points,outcomes=rates,
            schedule="Every physical cell rotates. After observed next-event progress in >= half its suffixes, favor its earlier, longer continuation on two of three visits; otherwise favor its later point.")
        write(path,record);return record


class Sampler:
    def __init__(self,group,pool,method,seed,folder,course,previous=None):
        self.group,self.pool,self.method,self.seed,self.folder,self.course=group,pool,method,seed,Path(folder),course
        self.rng=np.random.default_rng(seed+534)
        self.serial=0;self.starts=[0,0];self.obs={};self.feat={};self.jobs={};self.paths={}
        registered=curriculum(seed,int(self.folder.name.removeprefix("block"))) if course else {"points":[],"outcomes":{}}
        self.points,self.outcomes=registered["points"],registered["outcomes"]
        self.width=len(pool.procs)
        if previous:self.restore(previous)

    def next_job(self,k,restored):
        count=self.starts[int(restored)];self.starts[int(restored)]+=1
        if restored:
            points=sorted(self.points,key=lambda p:(p["tick"]%25!=0,p["phase_group"],p["scene"],p["side"],p["goal"]))
            # Each successive circuit visits all 4 x 6 x 3 registered cells.
            cells=sorted({(p["scene"],p["side"],p["goal"],p["phase_group"]) for p in points})
            key=cells[(count+(self.seed-1701)*17)%len(cells)]
            same=[p for p in points if (p["scene"],p["side"],p["goal"],p["phase_group"])==key]
            if key[3]==5 and count//len(cells)%2==0:
                same=[p for p in same if p.get("source")=="restored_student_start"] or same
            visit=count//len(cells)
            result=self.outcomes.get(str(key[3]))
            if result and visit%3!=2:
                point=min(same,key=lambda p:p["tick"]) if result[0]>=result[1]*.5 else max(same,key=lambda p:p["tick"])
            else:point=same[visit%len(same)]
            scene,side,goal=key[:3]
        else:
            side,goal=TASKS[count%4];scene=TRAIN[(count//4+self.seed-1701)%3];point=None
        name=f"ep{self.serial:08d}";self.serial+=1
        job=dict(id=name,scene=scene,side=side,goal=goal,method=self.method,role="train",
             origin=point["source"] if restored else "frame0",prefix_ticks=point["tick"] if point else 0,
             starting_group=point["phase_group"] if point else None,starting_event_count=point["actual_phase"] if point else 0,
             checkpoint=str(self.behavior),sha=self.sha,rng_seed=self.seed+self.serial)
        return job,point

    def fill(self,keys):
        if not keys:return
        choices={k:self.next_job(k,self.course and k%2==1) for k in keys}
        self.pool.submit({k:(("reset",j,p["path"]) if p else ("reset",j)) for k,(j,p) in choices.items()})
        # These native resets and host-side policy history restorations are independent.
        # Reserve all episode IDs in their old deterministic order before running either side.
        for k,(job,point) in choices.items():
            self.group.reset({k:instruction(job["side"],job["goal"])})
            if point:prefix(self.group,k,point)
        observations=self.pool.receive(keys)
        self.obs.update(observations)
        # Keep the original one-slot reset inference: already-running lanes are untouched.
        for k,(job,point) in choices.items():
            self.feat[k]=self.group.collect_features({k:observations[k]})[k]
            self.jobs[k]=dict(job=job,case=str(self.folder/"episodes"/job["id"]),versions=[],point=point)
            self.paths.pop(k,None)

    def chunk(self,dest,behavior,actor,credits,terminal_block=False):
        self.behavior=behavior;self.sha=digest(behavior)
        width=self.width
        if self.course:
            frame=list(range(0,width,2));late=list(range(1,width,2))
            quotas={}
            for members,total in ((frame,credits//2),(late,credits-credits//2)):
                for j,k in enumerate(members):quotas[k]=total//len(members)+int(j<total%len(members))
        else:quotas={k:credits//width+int(k<credits%width) for k in range(width)}
        rows=[];kinds=[]; completions=[]
        while any(quotas.values()):
            keys=[k for k in quotas if quotas[k]]
            self.fill([k for k in keys if k not in self.obs])
            a=act(self.group,self.feat,keys,self.rng,self.method!="M05-BC",actor)
            succ=self.pool.rpc({k:("step",v["action"]) for k,v in a.items()})
            next_feat=self.group.collect_features(succ)
            finishing={}
            for k in keys:
                run=self.jobs[k];j=run["job"];o=succ[k];quotas[k]-=1
                trunc=terminal_block and quotas[k]==0 and not o["done"]
                r=row(self.group.id,run["case"],"student",a[k],next_feat[k],self.obs[k],o,j["goal"],trunc)
                r.update(teacher_start=run["point"]["path"] if run.get("point") else "",origin=j["origin"],behavior_sha=self.sha,side=j["side"],goal=j["goal"],scene=j["scene"],
                         absolute_tick=o["steps"],first_contact=bool(np.any(o["force"]>.01) and not np.any(self.obs[k]["force"]>.01)))
                r["lane"]=k
                if self.group.observer is not None:
                    r.update(observed_base=a[k]["observed_base"],observed_next_base=next_feat[k]["observed_base"],
                             observed_valid=bool(self.group.observer_valid[k]))
                rows.append(r);kinds.append(j["origin"])
                if not run["versions"] or run["versions"][-1][1]!=str(behavior):run["versions"].append((self.obs[k]["steps"],str(behavior)))
                if o["done"] or trunc:
                    path=Path(run["case"]);keep=(j["origin"]=="frame0")
                    finishing[k]=("finish",str(path),keep,trunc)
                else:self.obs[k]=o;self.feat[k]=next_feat[k]
            finished=self.pool.rpc(finishing)
            for k,result in finished.items():
                run=self.jobs[k];path=Path(run["case"])
                write(path/"behavior.json",dict(versions=run["versions"],exploration=self.method!="M05-BC",seed=self.seed))
                if result["success"] and run["job"]["origin"]=="frame0":on_success(result,path,behavior)
                completions.append(str(path/"result.json"))
                for container in (self.jobs,self.obs,self.feat,self.paths):container.pop(k,None)
        path=shard(dest,rows,self.group.id,self.sha,
             observer_sha=getattr(self.group.observer,"source_sha",None),adapter_sha=getattr(self.group.adapter,"source_sha",None))
        if self.method=="M05-BC":
            valid=[r for r in rows if r["valid"]]
            if valid:
                fields=("state","base","label")+(("observed_base",) if self.group.observer is not None else ())
                np.savez_compressed(Path(dest)/"common_labels.npz",**{k:np.stack([r[k] for r in valid]) for k in fields})
        from scripts.multimodal.mm05_snapshot_codec import delta_path
        self.paths.update({k:str(delta_path(Path(dest),k)) for k in self.obs})
        self.pool.rpc({k:("capture",self.paths[k]) for k in self.obs})
        return path,dict(students=len(rows),substeps=sum(r["substeps"] for r in rows),frame0=kinds.count("frame0"),
           restored=len(rows)-kinds.count("frame0"),terminal=sum(r["terminated"] for r in rows),
           short_terminals=sum(r["terminated"] and r["substeps"]<10 for r in rows),truncated=sum(r["truncated"] for r in rows),
           cases=completions)

    def pack(self):
        return dict(rng=self.rng.bit_generator.state,group=self.group.capture(),serial=self.serial,starts=self.starts,
             feat=deepcopy(self.feat),jobs=deepcopy(self.jobs),paths=self.paths.copy(),width=self.width,obs=deepcopy(self.obs))

    def restore(self,p):
        self.rng.bit_generator.state=p["rng"];self.group.restore(p["group"])
        self.serial,self.starts=p["serial"],p["starts"]
        self.feat=p["feat"];self.jobs=p["jobs"];self.paths=p["paths"]
        if any(k>=self.width for k in self.paths):raise ValueError("Cannot shrink an unclosed world")
        self.obs=self.pool.rpc({k:("resume",path) for k,path in self.paths.items()})
        for k,v in self.obs.items():
            if not np.array_equal(v["p"],p["obs"][k]["p"]):raise ValueError("Restored native observation mismatch")
            self.obs[k]=p["obs"][k]
