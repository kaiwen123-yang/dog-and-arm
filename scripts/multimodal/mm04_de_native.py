"""One MM04 native lane. The learner sends clipped 23-channel actions; the original judge owns all exits."""
import sys
import os
import atexit
from collections import OrderedDict
from functools import lru_cache
from copy import deepcopy
from pathlib import Path
import pickle
import numpy as np
import mujoco as mj
from learning.b0.physics import build
from learning.multimodal.judge import DoorTaskJudge
from scripts.b0.eval_contact_segments import continuous_initial
from scripts.multimodal.collect_feasibility import teacher_config
from scripts.multimodal.correction_teacher import capture_physics, restore_physics
from scripts.multimodal.mm03_adapter import CommandTeacher
from scripts.multimodal.mm03_b_physics import BWriter, scene_for
from scripts.multimodal.mm03_b import emit
from scripts.multimodal.mm03_c_native import receive, send
from scripts.multimodal.mm02_physics import JUDGE_DYNAMIC


@lru_cache(maxsize=8)
def compiled_model(path, panel_rgb):
    # RobotSensors applies the scene colour to the model. Keep separate objects
    # for different colours, even when collision geometry shares a binary.
    return mj.MjModel.from_binary_path(str(path))


# A native lane runs one episode at a time. The RGB-D software is unchanged;
# retain the GL resources for the four distinct training geometries.
_WRISTS=OrderedDict()

def episode_sensors(model,cfg,color,cacheable):
    from learning.multimodal.sensors import RobotSensors
    if not cacheable:return RobotSensors(model,cfg["handle_site"],color),False
    key=(model._address,cfg["handle_site"],color)
    if key in _WRISTS:
        _WRISTS.move_to_end(key)
        return _WRISTS[key],True
    if len(_WRISTS)>=4:
        _,victim=_WRISTS.popitem(last=False)
        victim.close()
    sensor=RobotSensors(model,cfg["handle_site"],color)
    _WRISTS[key]=sensor
    return sensor,False

@atexit.register
def close_resident_wrists():
    while _WRISTS:
        _WRISTS.popitem()[1].close()

def simulate(job, src, dst):
    assert mj.__version__ == "3.3.0"
    stream_prefix=job.pop("one_way_teacher_protocol",False) and not job["evaluation"]
    scene = scene_for(job)
    cfg = teacher_config(job["side"],job["goal"],scene)
    from scripts.multimodal.mm03_plant import verified_file
    compiled = verified_file(Path(job["legacy"]),scene,job["side"],job["goal"],cfg)
    cache=os.environ.get("MM04_MODEL_CACHE")
    if not compiled and cache:
        compiled=verified_file(Path(cache),scene,job["side"],job["goal"],cfg)
    if not compiled and job["evaluation"] and os.environ.get("MM04_CONTACT_ROOT"):
        from scripts.multimodal.mm04_eval_plant import evaluation_file
        compiled=evaluation_file(os.environ["MM04_CONTACT_ROOT"],scene,job["side"],job["goal"],cfg)
    color=tuple(scene["panel_rgb"]) if scene.get("panel_rgb") is not None else None
    model=compiled_model(compiled,color) if compiled else build(cfg)
    assert abs(model.opt.timestep-.002) < 1e-12
    d, _, _ = continuous_initial(model,cfg,None)
    judge = DoorTaskJudge(model,cfg,job["side"],job["goal"])
    contact_root=os.environ.get("MM04_CONTACT_ROOT")
    if contact_root and not job["evaluation"]:
        from scripts.multimodal.mm03_wheel_contacts import wrap
        judge.meter=wrap(judge.meter,Path(contact_root))
    teacher = CommandTeacher(model,d,cfg) if not job["evaluation"] else None
    path = Path(job["path"])
    path.mkdir(exist_ok=True,parents=True)
    judge_monitor = None
    if contact_root and not job["evaluation"]:
        from scripts.multimodal import mm04_d_judge
        decision=Path(contact_root)/"D/judge-performance"/mm04_d_judge.version()/"approved.json"
        if decision.is_file() or os.environ.get("MM04_VERIFY_JUDGE")=="1":
            judge=mm04_d_judge.attach_training_judge(judge,Path(contact_root),path,job["side"])
            judge_monitor=mm04_d_judge
    cacheable=bool(compiled) and not job["evaluation"]
    sensors,warm_wrist=episode_sensors(model,cfg,color,cacheable)
    writer = BWriter(model,cfg,scene,job["side"],job["goal"],path.name,"MM04",sensors=sensors)
    writer.meta.update(source="prefix" if job["switch_at"] else "pure",source_policy=job["method"])
    # These prefix episodes have no full-recording output path. Still evaluate all
    # original sensors and supervise every student transition that enters replay.
    live_sensors=None
    if job["switch_at"] and not job.get("save_anchors") and not job["evaluation"]:
        from scripts.multimodal.mm04_d_observations import OnlineObservations
        live_sensors=OnlineObservations(sensors,writer.meta["policy_dt_s"])
    m = writer.mapping
    prefix_camera=None
    if cacheable and job["switch_at"] and contact_root:
        from scripts.multimodal.mm04_prefix_camera import load,scene_key
        location=Path(contact_root)/"resources/prefix-camera-v1"/scene_key(compiled,cfg,color)
        prefix_camera=load(location)
    cached_exposures=0
    prev = np.zeros(23,np.float32)
    n = students = 0
    peak_wheel = np.zeros(4)
    previous_finger=np.zeros(2)
    finger_samples=np.empty((10,2),dtype=np.float64)
    latched = False
    try:
        while True:
            t = float(d.time)
            saved=None
            if prefix_camera is not None and not latched and n%5==0:
                saved=prefix_camera.lookup(t,d.qpos,d.qvel)
            if live_sensors is None:
                p,image=writer.boundary(t,d.qpos,d.qvel,image=saved)
                stamp=writer.arrays["image_t"][-1]
                obj=writer.arrays["object_state"][-1]
            else:
                p,image,stamp,obj=live_sensors.observe(t,d.qpos,d.qvel,saved)
            if saved is not None and stamp==t:
                cached_exposures+=1
            done = bool(judge.failure or judge.passed)
            truncated = n >= job["remaining"] and not done
            prefix = judge.i < job["switch_at"] and not latched
            latched |= not prefix
            obs = dict(p=p,time=t,image=image if stamp == t else None,image_t=stamp,prev=prev,
                       done=done,truncated=truncated,teacher=prefix)
            if prefix and stream_prefix:
                # No replay row is produced from this teacher action. The policy
                # receives its actual camera, language context, proprioception and history.
                obs["one_way_teacher"]=True
            else:
                obs.update(phase=judge.i,steps=judge.steps,wheels=peak_wheel,object=obj,
                    velocity=d.qvel[:3].copy(),force=previous_finger,xy=d.qpos[:2].copy(),
                    station=judge.station.copy(),parking=judge.parking.copy(),last=judge.last,
                    success=judge.passed,failure=judge.failure)
            if not done and not truncated and job.get("save_anchors") and not prefix and n%64==0:
                if job.get("recover_snapshot_charge") and not (path/"previous_attempt.json").is_file():
                    emit(path/"previous_attempt.json",dict(control_intervals=n,physics_substeps=judge.steps,
                        teacher_intervals=n-students,student_intervals=students,
                        source="first pre-action snapshot boundary reproduced with identical physical prefix and switching criterion"))
                anchor = dict(physics=capture_physics(model,d),judge=deepcopy({k:getattr(judge,k) for k in JUDGE_DYNAMIC}),
                              teacher=teacher.snapshot(),tick=n,key=f"{path.name}-{n}",parent=job,
                              image_t=stamp,previous=prev.copy(),wheel=peak_wheel)
                with (path/f"anchor-{n:05d}.pkl").open("wb") as f: pickle.dump(anchor,f,protocol=5)
            label = teacher.before(d) if teacher is not None and not done and not truncated else None
            if label and (live_sensors is None or not obs.get("one_way_teacher")):
                # The recorder still needs a teacher label when the learner only
                # needs sensor history. Keep the two consumers independent.
                expert=np.r_[teacher.request,label.target[16:]]
                if not obs.get("one_way_teacher"):
                    obs["expert"]=expert
                    obs["expert_valid"]=bool(label.valid)
            send(dst,obs)
            if done or truncated: break
            if prefix and stream_prefix:
                raw=teacher.original_boundary_label.raw
            else:
                raw=receive(src)
                if prefix:raw=teacher.original_boundary_label.raw
            if not np.isfinite(raw).all() or raw.shape != (23,): raise ValueError("invalid actuator proposal")
            actual = np.clip(raw,-1,1).astype(np.float32)
            physical = m.offset + m.scale*actual
            if live_sensors is None:
                writer.action(raw,actual,physical,judge.phase,bool(label and label.valid))
                writer.arrays["judge_phase"].append(judge.i)
                writer.arrays["execution_source"].append(int(prefix))
                if label:
                    writer.arrays["expert_request"].append(expert[:2])
                    writer.arrays["expert_action_target"].append(label.target.copy())
                    writer.arrays["expert_label_valid"].append(bool(label.valid))
            servo=physical*m.finger_factor
            peak_wheel.fill(0.)
            for sub in range(10):
                if sub and teacher: teacher.before(d)
                q,v = d.qpos.copy(), d.qvel.copy()
                d.ctrl[m.actuator_ids] = servo + d.qfrc_bias[m.dof]*m.bias_gain
                mj.mj_step(model,d)
                need_slip=not contact_root or job["evaluation"] or (teacher is not None and teacher.needs_wheel_slip)
                c = judge.observe(d,q,v,return_wheel_slip=need_slip)
                if teacher: teacher.after(d,c)
                np.maximum(peak_wheel,c.normal,out=peak_wheel)
                finger_samples[sub]=c.finger_normal
                if live_sensors is None:
                    writer.arrays["applied_ctrl"][-1][sub]=d.ctrl[m.actuator_ids]
                if judge.failure or judge.passed: break
            count=sub+1
            sampled=finger_samples[:count]
            previous_finger=np.maximum.reduce(sampled,axis=0,initial=0.).astype(np.float32)
            if live_sensors is None:
                writer.arrays["contact"][-1]=previous_finger
                writer.arrays["both_contact_fraction"][-1]=int(np.count_nonzero(np.all(sampled>.01,axis=1)))
                writer.arrays["substeps"][-1]=count
                writer.arrays["wheel_load"].append(peak_wheel.astype(np.float32))
            prev = actual
            n += 1
            students += int(not prefix)
        result = dict(**judge.result(),pipelined_teacher_intervals=(n-students) if stream_prefix else 0,prefix_identical_exposures=cached_exposures,wrist_context_reused=warm_wrist,wrist_contexts=len(_WRISTS),compact_prefix_recorder=live_sensors is not None,image_wall_s=(live_sensors or writer).image_wall_s,control_intervals=n,student_intervals=students,teacher_intervals=n-students,
                      budget_truncate=truncated,origin="teacher_prefix" if job["switch_at"] else "frame0",
                      scene=job["scene"],side=job["side"],goal=job["goal"],evaluation=job["evaluation"],teacher_steps=n-students,ordered_event_count=len(judge.events),mode="prefix" if job["switch_at"] else "pure",source_policy=job["method"])
        if job.get("save_anchors") or (not job["switch_at"] and judge.passed):
            writer.save(path/"episode",judge.passed,judge.failure["reason"] if judge.failure else None,
                extra=dict(physical_config=cfg,case_result=result))
        if judge_monitor is not None:
            result["judge_profile"]=judge_monitor.finish_training_judge(judge)
        emit(path/"result.json",result)
        if not job["switch_at"] and not job["exploratory"] and judge.passed:
            from scripts.multimodal.mm03_videos import render
            render(path/"result.json",path/"episode",path/"same-episode-1080p25.mp4",job["method"],False)
        send(dst,result)
    except BaseException as exc:
        emit(path/"interrupted.json",dict(control_intervals=n,physics_substeps=judge.steps,
            completed_student_intervals=students,error=repr(exc)))
        raise
    finally:
        if not cacheable:writer.sensors.close()


def main():
    src,dst=sys.stdin.buffer,sys.stdout.buffer
    sys.stdout=sys.stderr
    while True:
        job=receive(src)
        if job is None: return
        simulate(job,src,dst)
if __name__=="__main__": main()

