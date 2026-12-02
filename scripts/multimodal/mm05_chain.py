"""One resumable MM05 high-level optimizer. A physical shard and its update have distinct receipts."""
import os
import time
from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from scripts.multimodal.mm03_a_train import save
from scripts.multimodal.mm05_common import *
from scripts.multimodal.mm05_cases import evaluate,conditions
from scripts.multimodal.mm05_data import bc_pool
from scripts.multimodal.mm05_policy import Group,precision
from scripts.multimodal.mm05_q import Q9
from scripts.multimodal.mm05_replay import Replay
from scripts.multimodal.mm05_rollout import Sampler

MEASURES=("students","substeps","frame0","restored","terminal","short_terminals","truncated")


class Chain:
    def __init__(self,stage,method,seed,block,parent=None):
        precision();torch.manual_seed(seed)
        self.stage,self.method,self.seed,self.block=stage,method,seed,block
        self.folder=ROOT/f"D/{stage}/{method}/{seed}/block{block}"
        self.folder.mkdir(parents=True,exist_ok=True)
        self.full=self.folder/"full.pt"
        parent_receipt="A/A0-initial-parent.json" if stage=="starter" else "A/A1-main-low.json"
        self.ident=read(ROOT/parent_receipt)["selected"][str(seed)]
        self.adapter=str(ROOT/f"C/{seed}/memory/full.pt") if method.endswith("MEM") else None
        self.world=None
        if method.endswith("WM"):
            from scripts.multimodal.mm05_world import OnlineModel
            self.world=OnlineModel(seed)
        adapter=None
        if self.adapter:
            from scripts.multimodal.mm05_memory import load_adapter
            adapter=load_adapter(self.adapter)
        self.group=Group(self.ident,adapter=adapter)
        # Anticipate an admitted MEM fork without changing the base behavior or its critic inputs.
        # Only derived centers are saved; no labels, oracle values, actions or gradients return to the base.
        screen=ROOT/"C/admission.json"
        if stage=="main" and method in ("M05-BC","M05-CUR") and block<=2 and screen.exists() and read(screen)["admitted"]:
            from scripts.multimodal.mm05_memory import load_adapter
            self.group.observer=load_adapter(ROOT/f"C/{seed}/memory/full.pt")
        self.group.enable_fixed_collection()
        self.learner=Q9(self.group.dim,"cuda")
        self.learner.noise_draw=torch.Generator(device="cuda").manual_seed(seed+4211)
        self.behavior=deepcopy(self.learner.actor).eval().requires_grad_(False)
        self.replay=Replay(self.ident,adapter_sha=getattr(adapter,"source_sha",None))
        self.rng=torch.Generator(device="cuda").manual_seed(seed+191)
        self.bc_rng=torch.Generator(device="cuda").manual_seed(seed+813*block)
        if self.adapter:
            from scripts.multimodal.mm05_reencode import adapted_bc
            self.bc,self.members=adapted_bc(self.ident,seed,block,self.group,self.folder)
        else:self.bc,self.members=bc_pool(self.ident,seed,block)
        self.course="CUR" in method
        self.do_q=method!="M05-BC"
        self.target=262144 if stage=="starter" else 524288
        self.totals={k:0 for k in MEASURES}
        self.start_counts=self.learner.counts.copy()
        self.chunk=self.due_q=self.due_actor=0;self.warmed=False
        self.sampler_pack=None
        self.async_steps=0
        if self.full.exists():self.load(self.full,True)
        elif parent:
            self.load(parent,False)
            # Boundaries close all original worlds. Continuations use the identical paid parent RNG.
            self.start_counts=self.learner.counts.copy()
        self.initial_sampler_rng=None
        if parent and not self.full.exists():
            pack=torch.load(parent,map_location="cpu",weights_only=False)
            self.initial_sampler_rng=pack["sampler"]["rng"] if pack.get("sampler") else None
        self.thread=ThreadPoolExecutor(1)
        write(self.folder/"contract.json",dict(stage=stage,method=method,seed=seed,block=block,
            parent=str(parent) if parent else None,identity=self.ident,adapter=self.adapter,BC_members=self.members,
            student_quota=self.target,frame0_fraction=.5 if self.course else 1.,discount="duration 1-step TD3",P95_gain=.2,
            failure_rate_gain=.10,actor_refresh="at most once per 256 total student decisions",max_collected_pending=1,
            training_physics="MuJoCo 3.3.0",policy_protocol=PROTOCOL))

    def load(self,path,same):
        p=torch.load(path,map_location="cpu",weights_only=False)
        if p["identity"]!=self.ident:raise ValueError("A different executing low or encoder requires fresh replay and Q")
        self.learner.load(p["learner"]);self.rng.set_state(p["draw"])
        torch.cuda.set_rng_state(p["cuda_rng"]);torch.set_rng_state(p["torch_rng"])
        paths=p["replay_shards"]
        if self.adapter and paths:
            target=self.replay.adapter_sha
            unencoded=[]
            for q in paths:
                meta=read(Path(q).parent/"identity.json")
                if target not in (meta.get("observer_sha"),meta.get("adapter_sha")):unencoded.append(q)
            if unencoded:
                from scripts.multimodal.mm05_reencode import reencode
                rebuilt=dict(zip(unencoded,reencode(unencoded,self.group,self.folder),strict=True))
                paths=[rebuilt.get(q,q) for q in paths]
        self.replay.load(paths,p.get("replay_pos",p["paid"]["students"]%self.replay.capacity))
        # Older pilots drew TD3 noise from the CUDA default generator.
        self.learner.noise_draw.set_state(p.get("noise_draw",p["cuda_rng"]))
        self.warmed=p["warmed"]
        self.due_q,self.due_actor=p["credit"]
        if same:
            if p["BC_members"]!=self.members or p["method"]!=self.method:raise ValueError("Checkpoint contract mismatch")
            self.totals=p["paid"];self.chunk=p["chunk"];self.start_counts=p["start_counts"]
            self.sampler_pack=p["sampler"];self.bc_rng.set_state(p["bc_draw"])

    def pack(self,sampler):
        return dict(schema="MM05-Q9-v1",method=self.method,identity=self.ident,adapter=self.adapter,
             learner=self.learner.pack(),actor_weights=self.learner.actor.state_dict(),replay_shards=self.replay.paths.copy(),
             replay_pos=self.replay.pos,noise_draw=self.learner.noise_draw.get_state(),draw=self.rng.get_state(),bc_draw=self.bc_rng.get_state(),cuda_rng=torch.cuda.get_rng_state(),
             torch_rng=torch.get_rng_state(),BC_members=self.members,chunk=self.chunk,paid=self.totals.copy(),
             retained=self.totals.copy(),rolled_back=0,start_counts=self.start_counts,warmed=self.warmed,
             credit=(self.due_q,self.due_actor),sampler=sampler,unconsumed_queue_ids=[],
             consumption_ack_through=self.chunk,physics_policy_protocol=PROTOCOL)

    def optimize(self,folder,sampler,actual,index):
        self.replay.append(folder/"rows.npz")
        n=actual["students"]
        for k in MEASURES:self.totals[k]+=actual[k]
        if self.do_q:
            self.due_q+=8*(n//256);self.due_actor+=4*(n//256)
            if self.replay.size>=32768 and not self.warmed:
                for _ in range(2048):self.learner.critic_step(self.replay.batch(self.rng),warm=True)
                self.warmed=True
            if self.warmed:
                while self.due_q>0:
                    self.learner.critic_step(self.replay.batch(self.rng));self.due_q-=1
                    if self.due_q%2==0 and self.due_actor:
                        self.learner.actor_step(self.replay.batch(self.rng));self.due_actor-=1
        for _ in range(n//256):
            ids=torch.randint(len(self.bc["state"]),(256,),generator=self.bc_rng,device="cuda")
            s,b,y=(self.bc[k][ids] for k in ("state","base","label"))
            term=self.world.actor_term(self.learner,s,b) if self.world else None
            self.learner.bc_step(s,b,y,term)
        self.chunk=index+1
        save(self.full,self.pack(sampler))
        write(folder/"consumed.json",dict(chunk=index,paid=self.totals,updates=self.learner.counts,remaining_credit=[self.due_q,self.due_actor]))
        write(self.folder/"progress.json",dict(paid=self.totals,updates=self.learner.counts,start_counts=self.start_counts,
             chunk=self.chunk,retained=self.totals,rolled_back=0,replay_rows=self.replay.size,acknowledged=index))

    def advance(self,pool,count=8192):
        start=time.monotonic()
        sampler=Sampler(self.group,pool,self.method,self.seed,self.folder,self.course,self.sampler_pack)
        if not self.sampler_pack and self.initial_sampler_rng:sampler.rng.bit_generator.state=self.initial_sampler_rng
        pending=None
        for i in range(self.chunk,min(self.chunk+count//256,self.target//256)):
            folder=self.folder/f"rollouts/{i:05d}";folder.mkdir(parents=True,exist_ok=True)
            behavior=folder/"behavior.pt"
            # Freeze one behavior version before the optimizer for the preceding chunk is released.
            self.behavior.load_state_dict(self.learner.actor.state_dict())
            if not behavior.exists():
                save(behavior,dict(identity=self.ident,actor_weights=self.behavior.state_dict(),adapter=self.adapter,method=self.method))
            else:self.behavior.load_state_dict(torch.load(behavior,map_location="cuda",weights_only=False)["actor_weights"])
            future=None
            if pending:
                required={"bc"} | ({"mm05-Q9","mm05-Actor"} if self.do_q else set())
                graph=self.learner.backward_graph
                # Graph capture is process-wide on CUDA. Warm every objective on the
                # foreground stream before overlapping steady-state captured updates with inference.
                if required.issubset(set(graph.graphs)|set(graph.unavailable)) or not graph.enabled:
                    future=self.thread.submit(self.optimize,*pending)
                else:self.optimize(*pending)
            staged=folder/"collected.pt"
            if staged.exists():
                stage=torch.load(staged,map_location="cpu",weights_only=False)
                actual,pack=stage["actual"],stage["sampler"];sampler.restore(pack)
            else:
                _,actual=sampler.chunk(folder,behavior,self.behavior,256,terminal_block=(i+1)*256==self.target)
                pack=sampler.pack()
                save(staged,dict(actual=actual,sampler=pack,unconsumed_queue_ids=[i],behavior_sha=digest(behavior)))
            if future:future.result()
            pending=(folder,pack,actual,i)
        if pending:self.optimize(*pending)
        self.sampler_pack=sampler.pack()
        write(self.folder/"slice.json",dict(students=self.totals["students"],width=len(pool.procs),seconds=time.monotonic()-start,
                 students_in_slice=count,paid=self.totals,actor_lag_chunks_max=1,input_rows_high_water_max=512))
        if self.chunk*256==self.target and self.course and self.totals["frame0"]*2!=self.target:
            raise ValueError("Restored/frame0 student quota mismatch")

    def finish(self):
        out=self.folder/"deploy.pt"
        save(out,dict(identity=self.ident,actor_weights=self.learner.actor.state_dict(),adapter=self.adapter,method=self.method))
        rows=evaluate(out,self.folder/"development",conditions(["tr_nominal"] if self.stage=="starter" else DEV),
            "dev",self.method,3,"all")
        if self.stage!="starter" and self.block in (2,4):
            evaluate(out,self.folder/"regression",conditions(PUBLIC),"public",self.method,3,"all")
        from scripts.multimodal.mm05_cases import score
        write(self.folder/"result.json",dict(checkpoint=str(self.full),sha256=digest(self.full),deploy=str(out),
             paid=self.totals,updates={k:self.learner.counts[k]-self.start_counts[k] for k in self.start_counts},development=score(rows)))
        self.thread.shutdown()
