"""MM04-local-v2. Native 3.3.0 reference collector and policy rollout worker."""
import argparse
from collections import deque
from functools import lru_cache
import hashlib
import math
import sys
import time
import json
import os
from pathlib import Path

import mujoco as mj
import numpy as np

from learning.b0.physics import build
from learning.multimodal.judge import DoorTaskJudge
from learning.multimodal.sensors import RobotSensors
from p6_base import BaseDrive, wheel_geometry, wheel_rates, signed_angle
from scripts.b0.eval_contact_segments import continuous_initial
from scripts.multimodal.collect_feasibility import teacher_config
from scripts.multimodal.correction_teacher import P6CorrectionTeacher
from scripts.multimodal.mm02_physics import scenes, emit

GROUPS = ("static_arm", "approach_stop", "turn_recenter", "arm_excursion", "contact_hold")
# Frozen before v2.1 collection: both directions, short/long turns, active arm and grasp.
REPAIR_INDICES = (0,1,6,8,9,14,15,16,17,22,23,24,25,30,32,33)


def case(index, split):
    group, variant = divmod(index, 8)
    if not 0 <= group < len(GROUPS):
        raise ValueError(index)
    # Training and evaluation use disjoint named physical conditions.
    scene = ("tr_nominal", "tr_load", "tr_offset")[variant % 3] if split == "train" else "va_pose"
    return dict(group=GROUPS[group], variant=variant, side=("pull","push")[variant % 2],
                goal=(15,25)[variant//2 % 2], scene=scene, split=split)


def request(job, seconds, start_yaw, yaw, cfg):
    variant, group = job["variant"], job["group"]
    sign = (-1 if variant % 2 else 1)
    if group == "approach_stop" and 2 <= seconds < 12:
        return np.array([sign * (.45 + .1 * (variant//2)) * cfg["straight_speed_m_s"], 0.])
    if group == "turn_recenter" and 2 <= seconds < 22:
        magnitude = (5., 10., 16., 24.)[variant//2]
        target = start_yaw + (sign * np.deg2rad(magnitude) if seconds < 12 else 0.)
        return np.array([0., np.clip(1.5*signed_angle(target-yaw), -cfg["yaw_rate_rad_s"], cfg["yaw_rate_rad_s"])])
    return np.zeros(2)


@lru_cache(maxsize=16)
def plant_spec(side,goal,scene,root):
    context=scenes()[scene]
    cfg=teacher_config(side,goal,context)
    if root is not None:
        from scripts.multimodal.mm03_plant import verified_file
        return cfg,verified_file(Path(root)/"B/collector-cache",context,side,goal,cfg)
    return cfg,None


@lru_cache(maxsize=2)
def load_model(compiled,source):
    # Geometry is read-only in this collector; every episode creates fresh MjData,
    # controllers, sensors, judge, counters, histories and an independent RNG.
    if compiled is not None:
        return mj.MjModel.from_binary_path(str(compiled))
    cfg,_=plant_spec(*source)
    return build(cfg)


def plant(side,goal,scene,root=None):
    key=(side,goal,scene,root)
    cfg,compiled=plant_spec(*key)
    return cfg,load_model(compiled,None if compiled is not None else key)


@lru_cache(maxsize=1)
def wheel_reader(root):
    from scripts.multimodal.mm03_wheel_contacts import prepare,load_kernel
    source=Path(__file__).parent/"native/mm03_wheel_normals.c"
    library=prepare(Path(root)/"B/collector-cache",source)
    return load_kernel(library,library.stat().st_mtime_ns,mj.mj_version())


def run(job, policy=None, rng=None, *, collector_root=None):
    if mj.__version__ != "3.3.0":
        raise RuntimeError(f"native MuJoCo 3.3.0 required, found {mj.__version__}")
    cfg,model = plant(job["side"],job["goal"],job["scene"],collector_root)
    if not np.isclose(model.opt.timestep, .002):
        raise ValueError(model.opt.timestep)
    d, _, _ = continuous_initial(model, cfg, None)
    drive = BaseDrive(model, d, cfg)
    sensors = RobotSensors(model, cfg["handle_site"])
    m = sensors.mapping
    judge = DoorTaskJudge(model, cfg, job["side"], job["goal"])
    if collector_root is not None:
        from scripts.multimodal.mm03_wheel_contacts import WheelNormals
        judge.meter=WheelNormals(judge.meter,wheel_reader(collector_root))
    tilt_rotation=np.empty((3,3))
    group = job["group"]
    teacher = P6CorrectionTeacher(model, d, cfg) if group in ("contact_hold","arm_excursion") else None
    legs = [np.flatnonzero(drive.legs == i).item() for i in m.actuator_ids[:12]]
    wheels = [np.flatnonzero(drive.wheels == i).item() for i in m.actuator_ids[12:16]]
    initial = np.r_[d.qpos[m.q[:12]], np.zeros(4), d.qpos[m.q[16:]]]
    initial[-1] /= m.finger_factor[-1]
    home = np.clip((initial - m.offset) / m.scale, -1., 1.)
    prev = np.zeros(23, dtype=np.float32)
    arm = home[16:].copy()
    hist, past = deque(maxlen=10), deque(maxlen=10)
    rows = []
    prefix = active = substeps = unloaded = 0
    force_age = np.zeros(model.nu, dtype=np.int64)
    fast=None
    if collector_root is not None and teacher is None:
        from scripts.multimodal.mm04_b_native_step import LocalStep
        fast=LocalStep(collector_root,model,d,m,judge,drive,cfg,force_age)
    fast_steps=mixed_steps=0
    failure = None
    last_load = np.zeros(4)
    stop_xy = start_yaw = stop_yaw = None
    last_drift = last_heading = 0.
    filtered_trim = 0.
    active_start = group not in ("contact_hold","arm_excursion")
    for tick in range(6000):
        if active >= job.get("decision_limit",1500) or failure:
            break
        if not active_start and prefix >= 4500:
            failure = "prefix_timeout"
            break
        # The actual engineering controller continuously reaches the appropriate
        # arm configuration. Only the arm/gripper target is held after contact.
        label = teacher.before(d) if teacher is not None else None
        if not active_start and ((group == "contact_hold" and judge.phase == "hold")
                                 or (group == "arm_excursion" and judge.phase == "reach_handle")):
            active_start = True
            arm = prev[16:].copy()
            if collector_root is not None and group=="contact_hold":
                # The contact prefix has physically finished. All seven arm
                # targets now remain at the actually executed handoff command.
                # Its query-only teacher is never used again in this local task.
                teacher=None
        p = sensors.proprio(d.qpos, d.qvel)
        for _ in range(10 if not hist else 1):
            hist.append(p.copy())
            past.append(prev.copy())
        if not active_start:
            actual = label.target.copy()
            prefix += 1
        else:
            # Every real prefix observation above remains in the policy history.
            # Only the student-active intervals need a query vector and local
            # low-level reference labels; the prefix actuator comes from P6.
            state = drive.state(d)
            if active == 0:
                start_yaw = state["yaw"]
            x = np.r_[hist[-1], np.mean(hist,0), past[-1], np.mean(past,0)].astype("f")
            cmd = request(job, active*.02, start_yaw or 0., state["yaw"], cfg)
            yaw_feedback = np.clip(cmd[1] + .8*(cmd[1]-state["yaw_rate"]), -cfg["travel_turn_limit_rad_s"],cfg["travel_turn_limit_rad_s"])
            # A bounded trim proportional to requested turn rate recentres at rest.
            trim = .12*np.tanh(yaw_feedback/max(cfg["yaw_rate_rad_s"], .01))
            if job.get("reference_version")=="v2.1":
                # A jump of opposite sign in the entire leg stance destabilized
                # the v2.0 reference at zero command. Angular-rate feedback now
                # drives only the differential wheel servo, with a stop deadband.
                yaw_feedback = np.clip(cmd[1]+.18*(cmd[1]-state["yaw_rate"]),-.12,.12)
                if cmd[1] == 0 and abs(state["yaw_rate"]) < .04:
                    yaw_feedback=0.
                target_trim=.045*np.tanh(cmd[1]/max(cfg["yaw_rate_rad_s"],.01))
                filtered_trim += (1.-np.exp(-.02/.45))*(target_trim-filtered_trim)
                trim=filtered_trim
            leg = drive.leg_rest + trim*drive.leg_yaw_gain
            axes, offsets = wheel_geometry(d, drive.body,drive.wheel_joints)
            rates = wheel_rates(axes, offsets, drive.radius, cmd[0],yaw_feedback)
            ref = np.clip((np.r_[leg[legs], rates[wheels]] - m.offset[:16]) / m.scale[:16], -1, 1)
            v = np.array([np.dot(d.xmat[drive.body].reshape(3,3)[:,0],d.qvel[:3]),state["yaw_rate"]])
            if group == "arm_excursion" and label is not None and judge.phase == "reach_handle":
                arm = label.target[16:].copy()
            elif group == "static_arm":
                arm = home[16:].copy()
                arm[1] = np.clip(arm[1] + .04*(job["variant"]//2), -1., 1.)
            first_stop = 22 if group == "turn_recenter" else 12 if group == "approach_stop" else 0
            if stop_xy is None and active*.02 >= first_stop:
                stop_xy, stop_yaw = state["xy"].copy(), state["yaw"]
            if job.get("export_gpu_start") and active==0:
                from scripts.multimodal.mm05_gpu_starts import export_start
                export_start(job,model,d,judge,teacher,m,arm,prev,hist,past,force_age,unloaded,home,prefix)
                if job.get("capture_start_only"):
                    sensors.close()
                    return {},dict(**job,prefix=prefix,active=0,physics_steps=substeps,failure=None),home[:12]
            low, latent = (ref,ref) if policy is None else policy(x,cmd,rng)
            actual = np.r_[low, arm].clip(-1.,1.)
            active += 1
        servo = (m.offset + m.scale*actual)*m.finger_factor
        count=0
        pending=False
        interval_loads=np.empty((10,4)) if job.get("mm05") else None
        if fast is not None:
            count,unloaded,pending,supported,failure=fast.advance(10,servo,unloaded,interval_loads)
            substeps+=count
            fast_steps+=count
            mixed_steps+=int(pending)
        for sub in range(count,10) if failure is None else ():
            if teacher is not None and sub:
                teacher.before(d)
            if not active_start:
                q, vel = d.qpos.copy(), d.qvel.copy()
            if pending:
                # The fused loop already advanced this mixed contact step. Score
                # that exact solved state without reintegrating or resetting it.
                pending=False
            else:
                d.ctrl[m.actuator_ids] = servo + d.qfrc_bias[m.dof]*m.bias_gain
                mj.mj_step(model,d)
            count += 1
            substeps += 1
            need_slip=teacher is not None and (collector_root is None or teacher.needs_wheel_slip or
                (not active_start and judge.phase in ("grasp","open","hold","release")))
            c=judge.meter.measure(d,wheel_slip=need_slip)
            supported=c.supported
            if interval_loads is not None: interval_loads[count-1]=c.normal
            if not active_start:
                judge.observe(d,q,vel,contact=c)
                failure = (judge.failure or {}).get("reason")
            if teacher is not None:
                teacher.after(d,c)
            unloaded = 0 if c.supported.all() else unloaded+1
            force_age[:] = np.where(abs(d.actuator_force)>=judge.effort, force_age+1,0)
            mj.mju_quat2Mat(tilt_rotation.reshape(-1),d.qpos[drive.root_q+3:drive.root_q+7])
            roll=math.atan2(tilt_rotation[2,1],tilt_rotation[2,2])
            pitch=math.asin(np.clip(-tilt_rotation[2,0],-1.,1.))
            if c.unexpected or unloaded*.002 >= cfg["unloaded_limit_s"]:
                failure = "unexpected_contact" if c.unexpected else "wheel_support"
            elif max(abs(pitch),abs(roll)) >= np.deg2rad(cfg["tilt_limit_deg"]):
                failure = "tilt"
            elif max(force_age)*.002 >= cfg["sat_limit_s"]:
                failure = "saturation"
            elif np.any((d.qpos[judge.arm_q]<judge.ranges[:,0]) | (d.qpos[judge.arm_q]>judge.ranges[:,1])):
                failure = "arm_joint_limit"
            if not np.isfinite(d.qpos).all() or any(d.warning.number):
                failure = "nonfinite_or_solver_warning"
            if failure:
                break
        if active_start:
            next_state = drive.state(d)
            drift = float(np.linalg.norm(next_state["xy"]-stop_xy)) if stop_xy is not None else 0.
            heading = abs(signed_angle(next_state["yaw"]-stop_yaw)) if stop_xy is not None else 0.
            error = ((np.array([np.dot(d.xmat[drive.body].reshape(3,3)[:,0],d.qvel[:3]),next_state["yaw_rate"]])-cmd)/[.07,.10])**2
            reward = (1.-.35*min(error.sum(),10.)-.4*(1.-supported.mean())
                      -.20*min(drift/.04+heading/.1,5.)-.10*(abs(next_state["roll"])+abs(next_state["pitch"]))/.15
                      -.05*np.mean(force_age>0)-.05*np.mean(np.abs(actual[:16]-prev[:16]))-2.*bool(failure))
            if job.get("mm05"):
                reward=(reward+2.*bool(failure))*(count/10.)-2.*bool(failure)
            rows.append((x,cmd.copy(),ref,v,last_load.copy(),actual[:16].copy(),latent,float(reward),
                         count,float(drift),float(heading),float(error.sum()),float(np.mean(supported))))
            if interval_loads is not None:
                rows[-1]+= (interval_loads[:count].min(0),interval_loads[:count].max(0),
                            (interval_loads[:count]<judge.meter.wheel_threshold_n).sum(0)*.002,)
            last_drift,last_heading=drift,heading
        last_load = supported.astype("f")
        prev = actual
    sensors.close()
    fields = ("features","command","teacher","velocity","load","actual","latent","reward","substeps","drift","heading","trackerr","support")
    if job.get("mm05"): fields+=("wheel_min","wheel_max","unloaded_s")
    arrays = {name:np.asarray(values,dtype="f") for name,values in zip(fields,zip(*rows))}
    if rows:
        arrays["load_mask"]=np.ones(len(rows),dtype=bool)
        if not prefix: arrays["load_mask"][0]=False
    if rows and job.get("mm05"):
        final_p=sensors.proprio(d.qpos,d.qvel)
        hist.append(final_p);past.append(prev.copy())
        final_x=np.r_[hist[-1],np.mean(hist,0),past[-1],np.mean(past,0)].astype("f")
        final_cmd=request(job,active*.02,start_yaw or 0.,drive.state(d)["yaw"],cfg).astype("f")
        arrays["next_features"]=np.vstack((arrays["features"][1:],final_x))
        arrays["next_command"]=np.vstack((arrays["command"][1:],final_cmd))
        # The 30 s local exercise is a sampling window. True physical faults terminate.
        arrays["terminated"]=np.zeros(len(rows),bool);arrays["terminated"][-1]=bool(failure)
        arrays["truncated"]=np.zeros(len(rows),bool);arrays["truncated"][-1]=not bool(failure)
        arrays["actual_dt"]=arrays["substeps"]*.002
    stats = dict(**job,prefix=prefix,active=active,physics_steps=substeps,failure=failure,
                 stop_drift_m=last_drift,stop_heading_rad=last_heading,
                 mean_tracking_mse=float(arrays["trackerr"].mean()) if rows else None,
                 passed=bool(active==1500 and not failure and last_drift<cfg["position_tol_m"] and
                             last_heading<np.deg2rad(cfg["heading_tol_deg"]) and np.mean(arrays["trackerr"])<.25))
    if collector_root is not None:
        stats.update(fused_wheel_steps=fast_steps,mixed_contact_handoffs=mixed_steps)
    return arrays,stats,home[:12]


def inference(path,sample):
    with np.load(path) as package:
        net=dict(package)
    def layer(x,key):
        return net[key+".weight"] @ x + net[key+".bias"]
    def step(x,cmd,rng):
        obs=np.clip((x-net["mean"])/net["std"],-8.,8.)
        est=layer(np.tanh(layer(obs,"est.0")),"est.2")
        inputs=np.r_[obs,cmd/net["velocity_units"],est[:2],1./(1.+np.exp(-np.clip(est[2:],-30,30)))].astype("f")
        mu=layer(np.tanh(layer(np.tanh(layer(inputs,"ctrl.0")),"ctrl.2")),"ctrl.4")
        z=mu+np.exp(net["log_std"])*rng.standard_normal(16).astype("f") if sample else mu
        actual=np.tanh(z)*net["bound"]
        actual[:12]+=net["home"]
        return actual.clip(-1.,1.),z
    return step


def legacy_inference(path):
    import torch
    from learning.multimodal.mm03_low import LowPolicy
    torch.set_num_threads(1)
    low=LowPolicy.load(path).eval()
    @torch.inference_mode()
    def step(x,cmd,rng):
        a,_=low.from_features(torch.tensor(x)[None],torch.tensor(cmd,dtype=torch.float32)[None])
        actual=a[0].numpy()
        return actual,actual
    return step


@lru_cache(maxsize=2)
def cached_policy(path,mtime,sample):
    return inference(path,sample)


def serve():
    stream=sys.stdout
    sys.stdout=sys.stderr
    for line in sys.stdin:
        job=json.loads(line)
        folder=Path(job["out"])
        folder.mkdir(parents=True,exist_ok=True)
        result_file=folder/"result.json"
        if not result_file.exists():
            started=time.monotonic()
            policy_path=Path(job["policy"])
            policy=cached_policy(str(policy_path),policy_path.stat().st_mtime_ns,job["sample"])
            before=load_model.cache_info()
            data,result,_=run(case(job["index"],"train"),policy,np.random.default_rng(job["seed"]),
                              collector_root=job["root"])
            n=int(np.count_nonzero(data["substeps"]==10)) if data else 0
            # Preserve comparable trace fingerprints using only the arrays already
            # produced by this paid training rollout.
            compare={k:hashlib.sha256(np.ascontiguousarray(v).view(np.uint8)).hexdigest()
                     for k,v in data.items()}
            result.update(policy=str(policy_path),valid_student_transitions=n,decision_digests=compare,
                          collector="persistent-v2",worker_pid=os.getpid(),wall_s=time.monotonic()-started,
                          cache_hit=load_model.cache_info().hits>before.hits,draw_seed=job["seed"])
            if job["sample"] and n:
                with (folder/"transitions.part").open("wb") as dest:
                    np.savez(dest,**{k:data[k][:n] for k in ("features","command","latent","reward")})
                os.replace(folder/"transitions.part",folder/"transitions.npz")
            emit(result_file,result)
        print(json.dumps({"ok":True,"episode":job["seed"]}),file=stream,flush=True)


def legacy_handoff(args):
    # A legacy one-shot launcher has no cooperative yield inside a long
    # iteration. Signal the trainer only at admission, before touching MuJoCo.
    name=os.environ.get("MM04_JOB_NAME","")
    if not args.policy or not args.output or args.split!="train" or not name:
        return
    switch=args.root/"B/collector-handoff"/name/"requested.json"
    if not switch.is_file(): return
    gate=json.loads(switch.read_text())
    parent=os.getppid()
    if (parent!=gate["trainer_pid"] or
        Path(f"/proc/{parent}/stat").read_text().split()[21]!=gate["trainer_start"] or
        args.output.parent!=Path(gate["folder"])/"episodes"):
        return
    if (args.output/"result.json").is_file(): return
    if (args.output/"transitions.npz").exists() or (args.output/"transitions.part").exists():
        raise RuntimeError("Ambiguous prior physics output at handoff")
    args.output.mkdir(parents=True,exist_ok=True)
    emit(args.output/"handoff-unstarted.json",dict(job=name,trainer=parent,native=os.getpid(),
         index=args.index,draw_seed=args.draw_seed,policy=str(args.policy),physics_steps=0,
         reason="persistent collector handoff before simulation",native_returncode=75))
    print(f"MM04_B_HANDOFF_NOT_STARTED {args.output}",file=sys.stderr,flush=True)
    raise SystemExit(75)


if __name__ == "__main__":
    if sys.argv[1:]==["--serve"]:
        serve()
        raise SystemExit(0)
    parser = argparse.ArgumentParser()
    parser.add_argument("--root",required=True,type=Path)
    parser.add_argument("--index",required=True,type=int)
    parser.add_argument("--split",choices=["train","dev"],required=True)
    parser.add_argument("--policy",type=Path)
    parser.add_argument("--legacy-policy",type=Path)
    parser.add_argument("--repair",action="store_true")
    parser.add_argument("--output",type=Path)
    parser.add_argument("--sample",action="store_true")
    parser.add_argument("--draw-seed",type=int,default=0)
    args=parser.parse_args()
    legacy_handoff(args)
    job=case(args.index,args.split)
    out=args.output or args.root/"B"/"reference"/args.split/f"{args.index:02d}"
    if args.repair:
        if args.split!="train" or args.index not in REPAIR_INDICES or args.policy or args.legacy_policy or args.output:
            raise ValueError("v2.1 reference collection uses the 16 predeclared train cases")
        job["reference_version"]="v2.1"
        out=args.root/"B"/"reference-v2.1"/f"{args.index:02d}"
    out.mkdir(parents=True,exist_ok=True)
    if not (out/"result.json").is_file():
        if args.legacy_policy and args.policy: raise ValueError("Supply one policy")
        policy=legacy_inference(args.legacy_policy) if args.legacy_policy else inference(args.policy,args.sample) if args.policy else None
        data,result,home=run(job,policy,np.random.default_rng(args.draw_seed))
        result["policy"]=str(args.policy or args.legacy_policy or "engineering-reference")
        with (out/"transitions.part").open("wb") as target:
            np.savez(target,home=home,**data)
        os.replace(out/"transitions.part",out/"transitions.npz")
        emit(out/"result.json",result)

