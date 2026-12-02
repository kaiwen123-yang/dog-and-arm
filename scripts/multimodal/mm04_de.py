"""Registered MM04 D/E commands. Run in the Torch environment with native .venv available."""
import argparse
from collections import deque
import hashlib
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
import torch
from scripts.multimodal.mm03_b import emit, freeze_file, REPO, TASKS, TRAIN
from scripts.multimodal.mm03_c_native import receive, send
from scripts.multimodal.mm04_gpu_slots import heavy
from scripts.multimodal.mm04_de_learning import Frozen, Learner, SCALE, payoff, samples, stack, transitions

DEV=("tr_nominal","va_pose")
REGRESSION=(*DEV,"te_combination","te_mm02_combo_a","te_mm02_combo_b")

def save(pt,data):
    pt.parent.mkdir(parents=True,exist_ok=True)
    temp=pt.with_name(f".{pt.name}.{os.getpid()}.tmp")
    torch.save(data,temp)
    os.replace(temp,pt)

def read(p): return json.loads(Path(p).read_text())
def digest(p):
    with Path(p).open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()

def dest(a,stage=None,variant=None,block=None):
    stage=stage or a.stage
    return a.root/("D" if stage in ("r59","main","evaluate") else "E")/stage/(variant or a.variant)/f"seed{a.seed}"/f"block{a.block if block is None else block}"

def instruction(side,goal): return f"{side} the door to {goal:g} degrees then release stow and exit"

def spec(a):
    r59=a.stage=="r59" or (a.stage=="evaluate" and not a.belief)
    path=a.legacy/"B/rounds/r59/H9/seed1702/paired/deploy.pt" if r59 else a.belief
    if not path or (not r59 and not a.low): raise ValueError("C-belief and B low must both be frozen")
    identity=digest(path)
    if r59 and identity!="25e632aa182bbd332842733483807e3167a0400cbfd3c55c7dfa7dbb967e1c93":
        raise ValueError("r59 H9 identity mismatch")
    return dict(parent=str(path),parent_sha256=identity,low=None if r59 else str(a.low),
                low_sha256=None if r59 else digest(a.low),seed=a.seed)

def historical(a,base):
    """Only original successful training teachers with actual high requests; never use dev/reg trajectories."""
    keys="t qpos qvel proprio previous_action image_t rgb depth depth_valid image_index object_state action_clipped expert_request expert_label_valid judge_phase substeps contact".split()
    choices={}
    for p in sorted((a.legacy/"B/teachers").glob("*/episode/metadata.json")):
        meta=read(p)
        if meta["split"]!="train" or meta.get("source")!="teacher" or not meta["success"]: continue
        if all((p.parent/(k+".npy")).is_file() for k in keys):
            choices.setdefault((meta["side"],int(meta["target_deg"])),p)
    if len(choices)!=4: raise FileNotFoundError(f"need all four intact successful training teachers, found {choices}")
    banks=[]
    for meta_path in choices.values():
        meta=read(meta_path)
        table={k:np.load(meta_path.parent/(k+".npy"),mmap_mode="r") for k in keys}
        n=len(table["substeps"])
        goal=meta["target_deg"]
        cfg=meta["physical_config"]
        station=np.asarray(cfg["base_xyz_m"][:2])
        parking=station-cfg["travel_m"]*np.array([np.cos(cfg["base_yaw_rad"]),np.sin(cfg["base_yaw_rad"])])
        base.reset(meta["task_text"])
        rows=[]
        last_frame=-1
        for i in range(n+1):
            image_idx=int(table["image_index"][i])
            image=tuple(table[k][image_idx] for k in ("rgb","depth","depth_valid")) if image_idx!=last_frame else None
            obs=dict(p=table["proprio"][i],prev=table["previous_action"][i],time=table["t"][i],
                image=image,image_t=table["image_t"][image_idx],phase=table["judge_phase"][i] if i<n else 12,
                force=table["contact"][max(0,i-1)],xy=table["qpos"][i,:2],object=table["object_state"][i],
                velocity=table["qvel"][i,:3],station=station,parking=parking,failure=False)
            s,b=base.feature(obs)
            if i:
                high=np.r_[table["expert_request"][i-1],table["action_clipped"][i-1,16:]]/SCALE
                rows.append(dict(s=old_s,b=old_b,s1=s,b1=b,source="historical_teacher",
                    r=payoff(old_obs,obs,table["action_clipped"][i-1],goal),label=high.clip(-1,1),
                    valid=bool(table["expert_label_valid"][i-1]),act=high.clip(-1,1),terminal=i==n,
                    substeps=int(table["substeps"][i-1]),episode_id=str(meta_path),complete=table["substeps"][i-1]==10))
            old_obs,old_s,old_b,last_frame=obs,s,b,image_idx
        banks.append(transitions(rows))
        print("Built real teacher replay",meta_path,len(rows),flush=True)
    return stack(banks),[str(p) for p in choices.values()]

def offline(a,base,identity):
    import fcntl
    key=identity["parent_sha256"][:16]+(identity["low_sha256"] or "old")[:12]
    folder=a.root/"D/shared"/key
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/"offline.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        target=folder/"teacher_replay.npz"
        if not target.is_file():
            bank,files=historical(a,base)
            freeze_file(folder/"offline.json",dict(episodes=files,history="frame0 causal",parent=identity["parent_sha256"]))
            np.savez(folder/"wip.npz",**bank)
            os.replace(folder/"wip.npz",target)
    with np.load(target) as f: return {k:f[k] for k in f}

class Lane:
    def __init__(self,a,base,learner,rng):
        self.a,self.base,self.learner,self.rng=a,base,learner,rng
        self.training_graph=None
        self.prefix_verified=(a.root/"F/performance/round3-stream/approved.json").is_file()
        self.p=subprocess.Popen([os.getenv("MM04_NATIVE_PYTHON",str(REPO/".venv/bin/python")),"-u","-m",
            "scripts.multimodal.mm04_de_native"],cwd=REPO,stdin=subprocess.PIPE,stdout=subprocess.PIPE)

    def close(self):
        try: send(self.p.stdin,None)
        except BrokenPipeError: pass
        self.p.wait()

    @torch.no_grad()
    def episode(self,job,noise):
        graph = None
        if not job["evaluation"] and str(self.base.device).startswith("cuda"):
            if self.training_graph is None:
                from scripts.multimodal.mm04_rollout_gpu import RolloutGraph
                self.training_graph = RolloutGraph(self.base,self.learner.actor)
            graph = self.training_graph
        text = instruction(job["side"],job["goal"])
        (graph if graph is not None else self.base).reset(text)

        def predict(obs):
            terminal = obs["done"] or obs["truncated"]
            eps = self.rng.normal(0,.04,9).astype(np.float32) if noise and not terminal else 0.
            if graph is not None:
                if obs.get("one_way_teacher"):
                    graph.advance_prefix(obs)
                    return None,None,None,None
                return graph.step(obs,eps)
            state,center = self.base.feature(obs)
            if terminal:
                return state,center,None,None
            combined = self.learner.actor.compose(self.base.tensor(state),self.base.tensor(center),
                                                  self.base.tensor(np.float32(eps)))[0].cpu().numpy()
            return state,center,combined,self.base.action(combined)

        send(self.p.stdin,dict(job,one_way_teacher_protocol=bool(self.prefix_verified and graph is not None and job["switch_at"])))
        obs=receive(self.p.stdout)
        s,b,high,raw=predict(obs)
        rows=[]
        while not (obs["done"] or obs["truncated"]):
            if not obs.get("one_way_teacher"):
                send(self.p.stdin,raw)
            nxt=receive(self.p.stdout)
            s1,b1,next_high,next_raw=predict(nxt)
            if not obs["teacher"] and not job["evaluation"]:
                rows.append(dict(s=s,b=b,s1=s1,b1=b1,act=high,label=np.asarray(obs["expert"])/SCALE,
                    valid=obs["expert_valid"],r=payoff(obs,nxt,raw,job["goal"]),source="student",terminal=nxt["done"],
                    substeps=nxt["steps"]-obs["steps"],truncated=nxt["truncated"],episode_id=job["path"],complete=nxt["steps"]-obs["steps"]==10))
            s,b,high,raw,obs=s1,b1,next_high,next_raw,nxt
        return receive(self.p.stdout),transitions(rows)

def checked_case(lane,job,noise=False):
    folder=Path(job["path"])
    freeze_file(folder/"reservation.json",job)
    if (folder/"result.json").exists() and (job["evaluation"] or (folder/"replay.npz").is_file()):
        replay=None if job["evaluation"] else dict(np.load(folder/"replay.npz"))
        return read(folder/"result.json"),replay
    if (folder/"dispatched.json").exists():
        raise RuntimeError(f"Interrupted native reservation requires reconciliation: {folder}")
    emit(folder/"dispatched.json",dict(pid=os.getpid()))
    result,bank=lane.episode(job,noise)
    if not job["evaluation"]:
        np.savez(folder/"replay.new.npz",**bank)
        os.replace(folder/"replay.new.npz",folder/"replay.npz")
    return result,bank

def job(a,path,case,remaining,prefix=0,evaluation=False,keep=False):
    scene,side,goal=case
    return dict(scene=scene,side=side,goal=goal,path=str(path),remaining=remaining,switch_at=prefix,
                save_anchors=keep,evaluation=evaluation,legacy=str(a.legacy),method=a.variant,
                exploratory=(not evaluation and a.variant!="M-BC"))

def qualify(a,where,case,ck,training_noise=False):
    if not case["success"] or case["origin"]!="frame0" or training_noise: return
    ident=f"{a.stage}-{a.variant}-{a.seed}-{a.block}-{where.name}-{hashlib.sha256(str(where).encode()).hexdigest()[:10]}"
    command=[sys.executable,"-m","scripts.multimodal.mm04_de","--stage","evaluate","--root",str(a.root),
             "--legacy",str(a.legacy),"--seed",str(a.seed),"--block",str(a.block),"--variant",a.variant,
             "--checkpoint",str(ck),"--evaluation-set","four"]
    if a.belief: command+=["--belief",str(a.belief),"--low",str(a.low)]
    emit(a.root/"success"/f"{ident}.json",dict(case=str(where/"result.json"),episode=str(where/"episode"),
        checkpoint=str(ck),independent_reload_argv=command,executor="pure_frame0"))


def evalset(a,lane,folder,ck,scenes,tag="development"):
    cases=[]
    for scene,(side,goal) in itertools.product(scenes,TASKS):
        case_id=f"{scene}-{side}{goal}"
        where=folder/tag/case_id
        result,_=checked_case(lane,job(a,where,(scene,side,goal),10**9,evaluation=True))
        qualify(a,where,result,ck)
        cases.append(result)
    emit(folder/(tag+".json"),cases)
    return cases

def actual(folder,counts,learner,state,**extra):
    emit(folder/"actual.json",dict(state=state,**counts,updates=learner.counts.copy(),optimizer_graph=learner.backward_graph.receipt(),
        hardware_motion_commands=0,extra_recovery_substeps=0,**extra))

def longest_native_episode(side,goal):
    """Maximum control intervals from frame zero, allowing rounding at every original judge phase."""
    import math
    from scripts.multimodal.collect_feasibility import teacher_config
    from learning.multimodal.judge import PHASES
    timeouts=dict(teacher_config(side,goal)["phase_timeout_s"])
    timeouts["reach_handle"]=timeouts["pregrasp"]+timeouts["approach_arm"]
    servo_limit=sum(math.ceil(timeouts[phase]/.002)+1 for phase in PHASES)
    return math.ceil(servo_limit/10)

def await_block_model(a,folder,paid,limit,bc_total,max_episode):
    remaining=limit-paid
    max_after=paid+min(remaining,max_episode)
    first=bc_total-256+1
    if max_after*bc_total//limit<first:return
    model_folder=dest(a,"model","shared",a.block)
    receipt=model_folder/"actual.json"
    if not receipt.is_file() or read(receipt).get("state")!="completed":
        emit(folder/"wait_for_block_model.json",dict(block=a.block,seed=a.seed,required=str(receipt),
            last_complete_checkpoint=str(folder/"latest.pt"),paid_controls=paid,
            next_episode_max_intervals=min(remaining,max_episode),max_bc_after_next_episode=max_after*bc_total//limit,
            first_model_bc_update=first,new_physics=0,new_updates=0))
        raise SystemExit(75)
    if not (folder/"bound-block-model.json").is_file():
        model=model_folder/"model.pt"
        bound=torch.load(model,map_location="cpu",weights_only=False)
        if bound["identity"]!=spec(a):raise ValueError("Current block model has different frozen parents")
        freeze_file(folder/"bound-block-model.json",dict(block=a.block,seed=a.seed,full=str(model),sha256=digest(model)))

def train(a):
    r59=a.stage=="r59"
    identity=spec(a)
    if a.stage=="main" and a.variant=="M-RL-WM":
        admission=read(a.root/"E/admission.json")
        if not admission["admitted"] or admission["selected"] not in ("H8-current","CF32-current"): raise ValueError("Missing paired WM admission")
    folder=dest(a)
    folder.mkdir(parents=True,exist_ok=True)
    ck=folder/"latest.pt"
    base=Frozen(identity["parent"],identity["low"],a.device)
    learner=Learner(base.dim,a.device)
    rng=np.random.default_rng(a.seed+100*a.block)
    if a.stage=="evaluate":
        learner.load(torch.load(a.checkpoint,map_location=a.device,weights_only=False)["learning"])
        lane=Lane(a,base,learner,rng)
        try: evalset(a,lane,folder,a.checkpoint,DEV[:1] if a.evaluation_set=="four" else DEV,
                     a.evaluation_set+"-"+digest(a.checkpoint)[:12])
        finally: lane.close()
        return
    limit=262144 if r59 else 524288
    bc_limit=512 if r59 else 2048
    rl=a.variant!="M-BC"
    freeze_file(folder/"configuration.json",dict(identity=identity,variant=a.variant,control_limit=limit,bc_limit=bc_limit,
        replay="half qualified complete historical training teachers and half real current student transitions",
        gamma=.99,return_steps=3,batch=256,td3_steps_per_256=[8,4],actor_bound=.25,
        scales=SCALE.tolist(),episode_origins="three frame0, one true P6 prefix; no restored starts",
        reward="2 per ordered event; 0.2 within-phase potential difference; finger excess above 20N, saturation costs; failure -1, support/contact extra -1",
        bc="same deterministic frozen member row stream across main variants; r59 50% old-skill zero residual",
        control_dt=.02,servo_dt=.002,original_judge=True))
    from scripts.multimodal.mm04_replay_window import FixedBC,ReplayWindow,Q_FIELDS
    bank=offline(a,base,identity)
    window=ReplayWindow(bank,a.device) if rl else None
    counts=dict(control_intervals=0,physics_substeps=0,teacher_intervals=0,student_transitions=0,episodes=0)
    start={k:0 for k in learner.counts}
    warm_paid=0
    def checkpoint():
        save(ck,dict(schema="MM04-D-residual-v1",identity=identity,learning=learner.pack(),
            progress=counts,start=start,warm_paid=warm_paid,rng=rng.bit_generator.state,torch_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],replay=str(folder/"episodes"),
            historical_replay=identity["parent_sha256"],episode_boundary=True))
    if ck.exists():
        state=torch.load(ck,map_location="cpu",weights_only=False)
        if state["identity"]!=identity: raise ValueError("Parent identity changed")
        learner.load(state["learning"])
        counts,start=state["progress"],state["start"]
        warm_paid=state.get("warm_paid",2048 if r59 else 0)
        # A live coordinator may have resumed the episode before the incident debit was
        # published. Attach that verified debit once and reduce future update allowances.
        rollback=folder/"optimizer-rollback.json"
        if r59 and counts["episodes"] and rollback.is_file() and "rolled_back_critic" not in counts:
            paid=read(rollback)
            counts["rolled_back_critic"]=paid["critic"]
            counts["rolled_back_actor_td3"]=paid["actor_td3"]

        rng.bit_generator.state=state["rng"]
        torch.set_rng_state(state["torch_rng"])
        if state["cuda_rng"]: torch.cuda.set_rng_state_all(state["cuda_rng"])
    else:
        if not r59 and a.block>1:
            prev=dest(a,block=a.block-1)/"latest.pt"
            saved=torch.load(prev,map_location="cpu",weights_only=False)
            if saved["identity"]!=identity: raise ValueError("parent changed between main blocks")
            learner.load(saved["learning"])
        elif rl:
            # Identical seed and identical offline rows once per main RL parent.
            import fcntl
            warm=(folder/"warm.pt") if r59 else (a.root/"D/shared"/identity["parent_sha256"][:16]/f"warm-{a.seed}.pt")
            warm.parent.mkdir(parents=True,exist_ok=True)
            with warm.with_suffix(".lock").open("a") as lock:
                fcntl.flock(lock,fcntl.LOCK_EX)
                if warm.exists(): learner.load(torch.load(warm,map_location="cpu",weights_only=False))
                else:
                    with heavy(a.root):
                        for _ in range(2048): learner.critic_step(window.sample(rng.integers(window.base,size=256)),warm=True)
                    save(warm,learner.pack())
                    warm_paid=2048
        if not r59:
            rng=np.random.default_rng([a.seed,a.block,433])
            torch.manual_seed(a.seed+100*a.block)
        start=learner.counts.copy()
        checkpoint()
    for i in range(max(0,counts["episodes"]-64),counts["episodes"]) if rl else ():
        f=folder/"episodes"/f"ep{i:06d}"/"replay.npz"
        if i==0 and (folder/"interrupted-first-reservation.json").is_file(): f=folder/"episodes/ep000000-attempt02/replay.npz"
        with np.load(f) as t: window.append({k:t[k] for k in Q_FIELDS})
    bc_bank=bank
    if not r59:
        # Include a common, frozen set of actual student correction labels.
        from scripts.multimodal.mm04_de_common import current_bc
        bc_bank=current_bc(a,base,identity,bank)
    valid=np.flatnonzero(bc_bank["valid"])
    fixed_bc=FixedBC(bc_bank,a.device)
    episode_bounds={}
    lane=Lane(a,base,learner,rng)
    try:
        while counts["control_intervals"]<limit:
            i=counts["episodes"]
            where=folder/"episodes"/f"ep{i:06d}"
            scene=TRAIN[(i//4)%len(TRAIN)]
            side,goal=TASKS[(i+i//4)%4]
            prefix=(10 if (i//4)%2==0 else 2) if i%4==0 else 0
            if a.variant=="M-RL-WM":
                if (side,goal) not in episode_bounds:episode_bounds[(side,goal)]=longest_native_episode(side,goal)
                await_block_model(a,folder,counts["control_intervals"],limit,bc_limit,episode_bounds[(side,goal)])
            rollout=job(a,where,(scene,side,goal),limit-counts["control_intervals"],prefix,keep=i<12 or i%64==0)
            previous_cost=folder/"interrupted-first-reservation.json"
            if i==0 and previous_cost.is_file():
                # The preceding process stopped at its first snapshot after the deterministic
                # teacher handoff. A full 256-s native reserve bounds both physical attempts.
                if rollout["switch_at"]!=10 or read(previous_cost)["id"]!="prequery-snapshot-r59":raise ValueError("unrecognized reservation")
                where=folder/"episodes"/"ep000000-attempt02"
                rollout.update(path=str(where),recover_snapshot_charge=True,remaining=rollout["remaining"]-12800)
            res,online=checked_case(lane,rollout,noise=rl)
            if i==0 and previous_cost.is_file():
                debit=read(where/"previous_attempt.json")
                if not (0<debit["control_intervals"]<=12800 and debit["physics_substeps"]==10*debit["control_intervals"]):
                    raise ValueError("reconstruction exceeds reservation")
                counts["control_intervals"]+=debit["control_intervals"]
                counts["physics_substeps"]+=debit["physics_substeps"]
                counts["teacher_intervals"]+=debit["teacher_intervals"]
                counts["interrupted_intervals"]=debit["control_intervals"]
                counts["interrupted_substeps"]=debit["physics_substeps"]
                counts["unretained_student_intervals"]=debit["student_intervals"]
                rollback=folder/"optimizer-rollback.json"
                if rollback.exists():
                    paid=read(rollback)
                    if paid["replay_rows"]!=len(online["state"]):raise ValueError("rollback membership changed")
                    counts["rolled_back_critic"]=paid["critic"]
                    counts["rolled_back_actor_td3"]=paid["actor_td3"]
                    # The saved first trajectory consumed exploration draws, including teacher prefix decisions.
                    rng.normal(0,.04,(res["control_intervals"],9))
                    for _ in range(paid["critic"]):
                        rng.integers(len(bank["act"]),size=128);rng.integers(len(online["state"]),size=128)
                        torch.randn((256,9),device=a.device)

                emit(folder/"reconciled-first-attempt.json",debit)
            if not rl and res["success"] and res["origin"]=="frame0":
                import shutil
                success_ck=where/"executing.pt"
                if not success_ck.exists(): shutil.copyfile(ck,success_ck)
                qualify(a,where,res,success_ck)
            if rl and len(online["state"]): window.append(online)
            counts["episodes"]+=1
            counts["control_intervals"]+=res["control_intervals"]
            counts["teacher_intervals"]+=res["teacher_intervals"]
            counts["physics_substeps"]+=res["physics_steps"]
            counts["student_transitions"]+=len(online["state"])
            with heavy(a.root):
                if rl and window.size:
                    goal_q=max(0,(counts["student_transitions"]//256)*8-counts.get("rolled_back_critic",0))
                    while learner.counts["critic"]-start["critic"]<goal_q:
                        offline_ids=rng.integers(window.base,size=128)
                        online_ids=rng.integers(window.size,size=128)
                        batch=window.sample(offline_ids,online_ids)
                        learner.critic_step(batch)
                        if (learner.counts["critic"]-start["critic"])%2==0: learner.actor_step(batch)
                needed=(counts["control_intervals"]*bc_limit)//limit
                while learner.counts["bc"]-start["bc"]<needed:
                    ix=learner.counts["bc"]-start["bc"]
                    row_rng=np.random.default_rng([a.seed,a.block,ix,710])
                    ids=row_rng.choice(valid,256)
                    batch=fixed_bc.sample(ids)
                    label=batch["label"].clone()
                    label[:,:1].clamp_(-1,1);label[:,1:2].clamp_(-learner.actor.yaw_limit,learner.actor.yaw_limit);label[:,2:].clamp_(-1,1)
                    if r59: label[:128]=batch["base"][:128].clamp(-1,1)
                    model_term=None
                    if a.variant=="M-RL-WM" and ix>=bc_limit-256:
                        from scripts.multimodal.mm04_e import main_term
                        model_term=main_term(a,base,learner,ix-(bc_limit-256))
                    metrics=learner.bc_step(batch["state"],batch["base"],label,model_term)
                    if metrics:
                        with (folder/"applied.jsonl").open("a") as f:f.write(json.dumps(dict(bc_step=ix+1,**metrics))+"\n")
                    if model_term is not None:
                        from scripts.multimodal.mm04_e import _ACTIVE
                        current=_ACTIVE[id(a)]
                        counts["cf_main_substeps"]=counts.get("cf_main_substeps",0)+current.substeps
                        counts["model_queries"]=counts.get("model_queries",0)+current.queries
                        current.substeps=current.queries=0
            checkpoint()
            if rl:
                emit(folder/"replay-window.json",dict(storage=str(window.target),chronological_rows=window.size,
                    recent_episodes=len(window.lengths),offline_rows=window.base,capacity_rows=window.capacity,
                    allocated_bytes=sum(x.nbytes for x in window.columns.values())))
            actual(folder,counts,learner,"running",paid_updates={k:(warm_paid if k=="critic_warm" else v-start[k]+counts.get("rolled_back_"+k,0)) for k,v in learner.counts.items()},episode_result=str(where/"result.json"))
            name=os.environ.get("MM04_JOB_NAME",f"D-r59-{a.seed}" if r59 else f"D-{a.variant}-{a.seed}-b{a.block}")
            if (a.root/"F/yield"/name).is_file(): raise SystemExit(75)

        cases=evalset(a,lane,folder,ck,DEV)
        if not r59 and a.block%2==0: evalset(a,lane,folder,ck,REGRESSION,"regression")
        actual(folder,counts,learner,"completed",paid_updates={k:(warm_paid if k=="critic_warm" else v-start[k]+counts.get("rolled_back_"+k,0)) for k,v in learner.counts.items()},development=str(folder/"development.json"),checkpoint=str(ck),
               max_ordered_events=max(len(c["events"]) for c in cases))
    finally: lane.close()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--legacy",type=Path,required=True)
    p.add_argument("--seed",type=int,choices=(1701,1702,1703),required=True)
    p.add_argument("--stage",choices=("r59","main","anchors","model","probe","direction","evaluate"),required=True)
    p.add_argument("--variant",default=None)
    p.add_argument("--block",type=int,default=0)
    p.add_argument("--belief",type=Path)
    p.add_argument("--low",type=Path)
    p.add_argument("--checkpoint",type=Path)
    p.add_argument("--evaluation-set",choices=("four","development"),default="four")
    p.add_argument("--device",default="cuda")
    a=p.parse_args()
    a.variant=a.variant or ("r59" if a.stage=="r59" else "shared")
    torch.set_num_threads(1)
    torch.manual_seed(a.seed)
    if a.stage=="main" and (a.variant not in ("M-BC","M-RL","M-RL-WM") or not 1<=a.block<=8):
        p.error("invalid main job")
    if a.stage=="r59" and (a.block!=0 or a.variant!="r59"): p.error("invalid r59 job")
    if a.stage in ("r59","main","evaluate"): train(a)
    else:
        from scripts.multimodal.mm04_e import run
        run(a)
if __name__=="__main__": main()
