"""Native 3.3 500-Hz plant, original absorbing judge, clean labels and suffix-only charges."""
import os
from pathlib import Path
import signal
import time
import numpy as np
from scripts.mm07.common import ABI,FROZEN,OLD,REG,ROOT,TASKS,digest,now,read,write
from scripts.mm07 import budget
from scripts.multimodal.obs_native import World
from scripts.mm07.snapshots import read_state as read_snapshot
from scripts.multimodal.mm05_native import write_snapshot
from scripts.multimodal.obs_actor import legal,language

def raw_feature(o,task,last):
    t=float(o["time"])
    return np.r_[legal(o["p"],o["prev"],o["executor"],task,np.array(t-o["image_t"]),np.array(.02 if last is None else t-last)),o["oracle"]].astype("f")

def prefix_features(s,job):
    if s is None:return np.empty((0,110),"f")
    a=s["arrays"];n=s["world"]["tick"];task=language(job["side"],job["goal"]);t=np.asarray(a["t"])[:n]
    prev=np.vstack((np.zeros(23,"f"),np.asarray(a["action_clipped"])))[:n]
    age=t-np.asarray(a["image_t"])[np.asarray(a["image_index"])[:n]]
    dt=np.diff(t,prepend=t[0]-.02)
    return np.column_stack((legal(np.asarray(a["proprio"])[:n],prev,np.asarray(a["executor"])[:n],np.tile(task,(n,1)),age,dt),np.asarray(a["oracle"])[:n])).astype("f")

def clock_only(world):
    # Preserve the registered sensor clock as a feature, while producing no image tensors for Oracle-only work.
    w=world.writer
    def boundary(t,q,v,image=None):
        a=w.arrays;p=w.sensors.proprio(q,v)
        a["t"].append(float(t));a["qpos"].append(q.copy());a["qvel"].append(v.copy());a["proprio"].append(p)
        a["object_state"].append(w.sensors.object_state(q,v))
        if not a["image_t"] or t-a["image_t"][-1]>=.1-1e-9:a["image_t"].append(float(t))
        a["image_index"].append(len(a["image_t"])-1)
        return p,None
    w.boundary=boundary

def finish_thin(world,dest,origin,keep):
    a=world.writer.arrays;j=world.j
    r=dict(**j.result(),draw=world.job,origin="restored_suffix" if origin else "frame0",method=world.job["method"],
        side=world.job["side"],goal=world.job["goal"],ordered_event_count=len(j.events),teacher_steps=world.source_counts["teacher"],
        paid_decisions=world.tick-origin,paid_substeps=j.steps-world.origin,peak_continuous_settle_s=world.peak_settle,
        force_impulse_Ns=world.force_integral,force_rms_N=(world.force_square/max(.002,world.d.time))**.5,
        native_s=world.native_s,render_s=world.writer.image_wall_s,shadow_failure=world.teacher.failure,truncated=not (j.passed or j.failure))
    if keep:
        ep=dest/"episode";ep.mkdir(exist_ok=True)
        n=len(a["action_clipped"]);subs=np.asarray(a["substeps"])
        new={"t":a["t"],"qpos":a["qpos"],"qvel":a["qvel"],"proprio":a["proprio"],"executor":a["executor"],
             "previous_action":np.vstack((np.zeros(23,"f"),a["action_clipped"])),"image_t":a["image_t"],"image_index":a["image_index"],
             "expert9":a["expert9"],"high9_valid":a["high9_valid"],"valid_transition":(subs>=1)&(subs<=10),"judge_phase":a["judge_phase"],
             "high9_applied":a["high9_applied"],"high9_requested":a["high9_requested"],"substeps":subs,"execution_source":a["execution_source"],
             "oracle":a["oracle"],"applied_ctrl":a["applied_ctrl"],"contact":a["contact"],"object_state":a["object_state"]}
        for key,value in new.items():np.save(ep/(key+".npy"),np.asarray(value))
        write(ep/"metadata.json",world.writer.meta|dict(draw=world.job,transitions=n,loss_from=origin,camera_modality="clock-only; no captured pixels",
             case_result=r,source_policy=world.job["method"],successful=r["success"],schema=ABI))
    return r

def calibrated_noise(task,ph,noise,rng):
    count,mean,cov=noise
    available=np.flatnonzero(count[task])
    if not len(available):return np.zeros(9),None
    phase=min(available,key=lambda k:abs(int(k)-ph))
    mat=(cov[task,phase]+cov[task,phase].T)/2
    vals,vecs=np.linalg.eigh(mat)
    return vecs@(np.sqrt(np.maximum(0,vals))*rng.standard_normal(9)),int(phase)

def run(spec,dest):
    from multiprocessing.connection import Client
    dest=Path(dest);dest.mkdir(parents=True,exist_ok=True)
    if (dest/"result.json").is_file():return read(dest/"result.json")
    w=None;c=None;taken=0;nstep=0;grant=0;partial=False;stop=[False]
    for sig in (signal.SIGTERM,signal.SIGINT):signal.signal(sig,lambda *a:stop.__setitem__(0,True))
    ident=spec["id"];a=budget.begin(ident,spec["role"],spec.get("teacher_attempt"))
    try:
        job=dict(spec["draw"]);job.update(role=spec["role"],method=spec["controller"])
        snapshot=spec.get("snapshot")
        s=read_snapshot(snapshot) if snapshot else None
        if s and "snapshot_abi" in s:
            if s["snapshot_abi"]!=ABI:raise ValueError("Unknown MM07 stage snapshot")
            s=s["native"]
        w=World(ROOT,job);camera=spec.get("camera",False)
        if not camera:clock_only(w)
        if s:
            o=w.restore(s,as_start=True)
            # A restored pending observation and shadow scratch must refer to this boundary.
            w.writer.sensors.object_state(w.d.qpos,w.d.qvel)
            import mujoco
            w.teacher.scratch.qpos[:]=w.d.qpos;w.teacher.scratch.qvel[:]=w.d.qvel
            mujoco.mj_forward(w.m,w.teacher.scratch)
        else:o=w.observe()
        origin=w.tick;inherited=w.j.i;prior_teacher=int(w.source_counts["teacher"]);last=float(w.writer.arrays["t"][-2]) if origin else None
        task=language(job["side"],job["goal"]);task_id=int(np.argmax(task))
        controller=spec["controller"];policy=spec.get("policy")
        if policy:
            c=Client(str(ROOT/"resources/oracle.sock"),family="AF_UNIX")
            c.send(("init",policy,spec["sha"],prefix_features(s,job)));ack=c.recv()
            if ack is not True:raise RuntimeError(ack)
        rng=np.random.default_rng([job["draw_index"],1903,spec.get("rep",0)])
        noise=None
        if spec.get("dart"):
            d=read(ROOT/"data/dart.json");noise=tuple(np.array(d[k]) for k in ("count","mean","covariance"))
        diag=[];noise_log=[];clipped=np.zeros(2,int);nav=None;quality=None
        if spec.get("navigation") or spec.get("vision") or controller=="engineering-sensors":
            from scripts.mm07.sensors import Navigation
            nav=Navigation(w,spec)
        if spec.get("quality"):
            from scripts.mm07.physical import Loads
            quality=Loads(w,dest,spec)
        stage_written=set()
        while not o["done"] and w.tick-origin<spec.get("limit",10000):
            if not grant:
                grant=budget.reserve(a,min(128,spec.get("limit",10000)-(w.tick-origin)),taken,nstep)
                taken=nstep=0
                if grant==0 or stop[0] or (ROOT/"STOP").exists():break
            if spec.get("end_phase") is not None and w.j.i>=spec["end_phase"]:break
            if spec.get("snapshots") and not o["done"] and w.j.i not in stage_written and w.j.i in spec["snapshots"]:
                phase=w.j.i;tmp=dest/f"stage-{phase:02d}.pkl.zst"
                hidden=None
                if c:c.send(("state",));hidden=c.recv()
                write_snapshot(tmp,dict(snapshot_abi=ABI,native=w.snapshot(),policy_sha=spec.get("sha"),gru_before_current=hidden,
                     hold="no additional HOLD",loss_from=w.tick,split=job["split"],draw=job,source_key=ident))
                write(tmp.with_suffix(".json"),dict(path=str(tmp),sha256=digest(tmp),phase=phase,origin=ident,split=job["split"],tick=w.tick))
                stage_written.add(phase)
            clean=o["expert"].copy();cmd=clean.copy()
            if c:
                x=raw_feature(o,task,last)
                if nav and controller in ("visual","residual"):
                    nav.estimate(o);x[85:]=nav.feature25
                c.send(("act",x));pred=c.recv()
                if isinstance(pred,dict):raise ValueError(pred)
                cmd=np.asarray(pred).copy()
                if spec.get("teacher_base"):cmd[:2]=clean[:2]
                if spec.get("teacher_arm"):cmd[2:]=clean[2:]
            if nav and controller not in ("visual","residual"):cmd=nav.action(o)
            if spec.get("deadzone"):
                mask=np.abs(cmd[:2])<np.asarray(spec["deadzone"]);clipped+=(mask & (cmd[:2]!=0));cmd[:2][mask]=0.
            if spec.get("contact_variant")=="slow-reference":
                if w.j.i in (2,3,4,5):cmd[2:8]=w.prev[16:22]+.65*(cmd[2:8]-w.prev[16:22])
            if spec.get("contact_variant")=="reference-limit":
                mp=w.writer.mapping;q=(o["p"][16:22]-mp.offset[16:22])/mp.scale[16:22];cmd[2:8]=q+np.clip(cmd[2:8]-q,-.08,.08)
            if noise:
                err,phase=calibrated_noise(task_id,w.j.i,noise,rng);pert=spec["dart"]*err
                cmd=np.clip(clean+pert,-np.r_[w.actual.bounds,np.ones(7)],np.r_[w.actual.bounds,np.ones(7)])
                noise_log.append([phase,*pert,*cmd])
            if spec["role"]=="diagnostics":
                diag.append([w.d.time,*clean[:2],*cmd[:2],*o["executor"],*o["oracle"][:4],*o["oracle"][14:16],w.j.i,float(w.j.ready)*.002])
            last=o["time"];before=w.j.steps;partial=True
            o=w.step(cmd,source=("teacher" if controller in ("teacher","dart","contact") else "student"))
            partial=False;taken+=1;nstep+=w.j.steps-before;grant-=1
        if camera:
            r=w.finish(dest/"captured",truncated=not o["done"])
            (dest/"captured/episode").rename(dest/"episode")
        else:r=finish_thin(w,dest,origin,spec.get("keep",False) or w.j.passed)
        r.update(id=ident,role=spec["role"],controller=controller,source_revision=os.environ["MM07_REV"],policy=policy,actor_sha=spec.get("sha"),
                 inherited_events=inherited,suffix_events=len(w.j.events)-inherited,suffix_teacher_steps=w.source_counts["teacher"]-prior_teacher,
                 formal_frame0=bool(not origin and controller in ("oracle","visual","engineering-sensors","residual") and not spec.get("diagnostic")),
                 origin="restored_suffix" if origin else "frame0",split=job["split"],capture_margin_min=None,dev_functional_success=None,
                 criterion_sha=None,progress_source="original_formal_judge_and_shadow",deadzone_counts=clipped.tolist(),loss_from=origin,
                 max_continuous_ready_s=w.peak_settle,at=now(),actual_hardware_commands=0)
        r["frame0_full"]=bool(r["formal_frame0"] and r["success"] and len(w.j.events)==12 and not r["suffix_teacher_steps"])
        r["conditioned_grip"]=bool(origin and inherited<=3 and len(w.j.events)>=4)
        if diag:np.save(dest/"controls.npy",np.asarray(diag))
        if noise_log:np.save(dest/"dart-noise-executed.npy",np.asarray(noise_log))
        if quality:r["physical_quality"]=quality.finish()
        if nav:r["navigation"]=nav.finish()
        write(dest/"result.json",r);budget.close(a,taken,nstep,"done",str(dest/"result.json"),True);a=None
        return r
    except BaseException as exc:
        if a is not None:budget.close(a,taken,nstep,"failed",repr(exc),False,int(partial))
        raise
    finally:
        if c:c.close()
        if w:w.close()
