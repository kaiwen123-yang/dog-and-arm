"""Persistent native environments. Decisions end at the original judge's exact substep."""
import os
import pickle
import sys
from copy import deepcopy
from pathlib import Path

import mujoco as mj
import numpy as np

from learning.multimodal.judge import DoorTaskJudge
from scripts.b0.eval_contact_segments import continuous_initial
from scripts.multimodal.collect_feasibility import teacher_config
from scripts.multimodal.correction_teacher import capture_physics, restore_physics
from scripts.multimodal.mm02_physics import JUDGE_DYNAMIC, scenes
from scripts.multimodal.mm03_adapter import CommandTeacher
from scripts.multimodal.mm03_b_physics import BWriter
from scripts.multimodal.mm03_c_native import send,receive
from scripts.multimodal.mm03_plant import verified_file
from scripts.multimodal.mm04_de_native import compiled_model,episode_sensors
from scripts.multimodal.mm04_eval_plant import evaluation_file
from scripts.multimodal.mm05_common import ROOT,PREV,REG,TRAIN,read,write


class World:
    def __init__(self,job):
        if mj.__version__!="3.3.0": raise ValueError(mj.__version__)
        self.job=job.copy()
        catalog=scenes()
        if job["scene"] not in catalog:
            receipt=read(ROOT/"F/heldout-open.json")
            if job["scene"] not in receipt["scenes"] or job["role"]!="heldout": raise ValueError("Unsealed condition")
            catalog.update({s["id"]:s for s in receipt["scenes"].values()})
        scene=catalog[job["scene"]]
        if job["role"] in ("train","teacher","probe") and scene["id"] not in TRAIN: raise ValueError("Evaluation scene entered training")
        self.cfg=teacher_config(job["side"],job["goal"],scene)
        compiled=verified_file(PREV/"B/collector-cache",scene,job["side"],job["goal"],self.cfg)
        if not compiled: compiled=evaluation_file(ROOT,scene,job["side"],job["goal"],self.cfg)
        color=tuple(scene["panel_rgb"]) if scene.get("panel_rgb") is not None else None
        self.m=compiled_model(compiled,color)
        self.exposure_identity=(str(compiled),color,job["side"],self.cfg["handle_site"])
        if self.m.opt.timestep!=.002: raise ValueError(self.m.opt.timestep)
        self.d,_,_=continuous_initial(self.m,self.cfg,None)
        self.j=DoorTaskJudge(self.m,self.cfg,job["side"],job["goal"])
        from scripts.multimodal.mm03_wheel_contacts import wrap
        self.j.meter=wrap(self.j.meter,ROOT)
        if job["role"] in ("train","probe"):
            from scripts.multimodal import mm04_d_judge
            previous=ROOT/"D/judge-performance"/mm04_d_judge.version()/"approved.json"
            if previous.is_file():
                self.j=mm04_d_judge.attach_training_judge(self.j,ROOT,ROOT/"D"/job["id"],job["side"])
        self.teacher=CommandTeacher(self.m,self.d,self.cfg) if job["role"] in ("teacher","train","probe") else None
        sensor,_=episode_sensors(self.m,self.cfg,color,True)
        self.writer=BWriter(self.m,self.cfg,scene,job["side"],job["goal"],job["id"],"MM05",sensors=sensor)
        self.writer.meta.update(source=("teacher" if job["role"]=="teacher" else "pure"),source_policy=job["method"],origin=job.get("origin","frame0"))
        self.prev=np.zeros(23,np.float32)
        self.force=np.zeros(2,np.float32)
        self.wheel=np.zeros(4,np.float32)
        self.visible_time=None
        self.visible=False
        self.origin_steps=0
        self.peak_continuous_settle_s=0.
        self.last_label=None
        self.ticks=0
        self.obs=None
        self.rng=np.random.default_rng(job.get("rng_seed",0))
        self.prior_snapshot=None
        self.prior_lengths={}

    def observe(self):
        w,d,j=self.writer,self.d,self.j
        t=float(d.time)
        if self.ticks==0 and t==0. and self.job["role"]=="train":
            from scripts.multimodal.mm05_native_cache import frame_zero
            p,image=frame_zero(w,d,self.exposure_identity)
        else:p,image=w.boundary(t,d.qpos,d.qvel)
        stamp=w.arrays["image_t"][-1]
        obj=w.arrays["object_state"][-1]
        terminal=bool(j.failure or j.passed)
        is_new=abs(stamp-t)<1e-8
        self.last_label=self.teacher.before(d) if self.teacher and not terminal else None
        obs=dict(p=p,prev=self.prev.copy(),time=t,image=image if is_new else None,image_t=stamp,
                 phase=j.i,steps=j.steps,velocity=d.qvel[:3].copy(),xy=d.qpos[:2].copy(),station=j.station.copy(),
                 parking=j.parking.copy(),force=self.force.copy(),wheels=self.wheel.copy(),object=obj,
                 success=j.passed,failure=j.failure,done=terminal,expert_valid=bool(self.last_label and self.last_label.valid))
        if self.last_label is not None:
            obs["expert"]=np.r_[self.teacher.request,self.last_label.target[16:]].astype("f")
        if self.job.get("oracle"):
            # Only the explicitly named diagnostic process asks for these features.
            b=self.m.body("m1_base_link").id
            h=self.m.joint("door_single_hinge").id
            grip=self.m.geom("door_single_"+("front" if self.job["side"]=="pull" else "back")+"_handle_grip").id
            sd=w.sensors.scratch
            R=sd.xmat[b].reshape(3,3); T=sd.site_xmat[j.tcp].reshape(3,3)
            pt=sd.site_xpos[j.handle]; axis=sd.geom_xmat[grip].reshape(3,3)[:,2]
            v=d.qvel; q=d.qpos
            obs["oracle"]=np.r_[(pt-sd.xpos[b])@R,(pt-sd.site_xpos[j.tcp])@T,axis@R,axis@T,sd.xaxis[h]@R,
                q[j.hinge.qposadr.item()],np.deg2rad(self.job["goal"]),R[:,0]@v[:3],R[2]@v[3:6],
                (np.r_[j.station-q[:2],0.]@R)[:2],(np.r_[j.parking-q[:2],0.]@R)[:2]].astype("f")
        self.obs=obs
        return obs

    def step(self,action):
        w,j,d=self.writer,self.j,self.d
        if self.obs["done"]: raise ValueError("Step after terminal")
        engineering=action is None
        if engineering:
            if self.job["role"]!="teacher": raise ValueError("Teacher action in student lane")
            action=self.teacher.original_boundary_label.raw.copy()
        action=np.asarray(action,np.float32)
        if action.shape!=(23,) or not np.isfinite(action).all(): raise ValueError("Invalid action")
        actual=action.clip(-1,1)
        m=w.mapping
        physical=m.offset+m.scale*actual
        w.action(action,actual,physical,j.phase,self.obs["expert_valid"])
        a=w.arrays
        a["judge_phase"].append(j.i)
        a["execution_source"].append(int(engineering))
        if self.last_label:
            a["expert_request"].append(self.obs["expert"][:2])
            a["expert_action_target"].append(self.last_label.target.copy())
            a["expert_label_valid"].append(self.obs["expert_valid"])
        loads=np.zeros((10,4),np.float32); forces=np.zeros((10,2),np.float32)
        unsupported=np.zeros((10,4),bool)
        servo=physical*m.finger_factor
        for sub in range(10):
            if sub and self.teacher: self.teacher.before(d)
            q,v=d.qpos.copy(),d.qvel.copy()
            d.ctrl[m.actuator_ids]=servo+d.qfrc_bias[m.dof]*m.bias_gain
            mj.mj_step(self.m,d)
            c=j.observe(d,q,v,return_wheel_slip=bool(self.teacher and self.teacher.needs_wheel_slip))
            if j.last.get("phase")=="settle":
                self.peak_continuous_settle_s=max(self.peak_continuous_settle_s,j.last.get("continuous_ready_s",0.))
            if self.teacher:self.teacher.after(d,c)
            w.substep(d.ctrl[m.actuator_ids],c.finger_normal)
            loads[sub]=c.normal;forces[sub]=c.finger_normal;unsupported[sub]=~c.supported
            if j.failure or j.passed: break
        n=sub+1
        self.prev=actual.copy();self.ticks+=1
        self.force=forces[:n].max(0);self.wheel=loads[:n].max(0)
        a["wheel_load"].append(self.wheel.copy())
        a["wheel_load_min"].append(loads[:n].min(0))
        a["wheel_unloaded_s"].append(unsupported[:n].sum(0)*.002)
        a["unloaded_counter"].append(int(j.unloaded))
        obs=self.observe()
        obs.update(wheel_min=a["wheel_load_min"][-1],unloaded_s=a["wheel_unloaded_s"][-1],
                   unloaded_counter=int(j.unloaded),bilateral_substeps=int((forces[:n]>.01).all(1).sum()),
                   physical_action_applied=physical,applied_ctrl=a["applied_ctrl"][-1][:n].copy())
        return obs

    def snapshot(self):
        return dict(schema="mm05-native-boundary-v1",job=self.job,physics=capture_physics(self.m,self.d),
             judge=deepcopy({k:getattr(self.j,k) for k in JUDGE_DYNAMIC}),
             # A short true terminal has no next control-boundary teacher query. Its native
             # physics, arrays, last command and original judge remain fully inspectable.
             teacher=self.teacher.snapshot(pending_boundary=True) if self.teacher and
                     (not self.obs["done"] or not self.teacher.step%10) else None,label=self.last_label,
             teacher_inactive_at_absorbing_terminal=bool(self.teacher and self.obs["done"] and self.teacher.step%10),
             original_label=self.teacher.original_boundary_label if self.teacher else None,
             arrays=self.writer.arrays,phases=self.writer.phases,last_image=self.writer.last_image,
             prev=self.prev,force=self.force,wheel=self.wheel,obs=self.obs,ticks=self.ticks,
             origin_steps=self.origin_steps,peak_continuous_settle_s=self.peak_continuous_settle_s,rng=self.rng.bit_generator.state)

    def restore(self,s,as_start=False):
        if (self.job["scene"],self.job["side"],self.job["goal"])!=tuple(s["job"][k] for k in ("scene","side","goal")):
            raise ValueError("Snapshot physical scene mismatch")
        self.d=restore_physics(self.m,s["physics"])
        self.j.__dict__.update(s["judge"])
        if self.teacher:
            self.teacher.restore(s["teacher"])
            self.teacher.original_boundary_label=s["original_label"]
        self.last_label=s["label"]
        self.writer.arrays=s["arrays"];self.writer.phases=s["phases"];self.writer.last_image=s["last_image"]
        for k in ("prev","force","wheel","obs","ticks","origin_steps"): setattr(self,k,s[k])
        self.peak_continuous_settle_s=s.get("peak_continuous_settle_s",0.)
        if as_start: self.origin_steps=self.j.steps
        self.rng.bit_generator.state=s["rng"]
        return self.obs

    def finish(self,path,retain,truncated):
        j=self.j
        # Counts below describe the paid suffix of this run. Full prefix arrays keep their source labels.
        a=self.writer.arrays
        cut=int(np.sum(a["substeps"]))-self.origin_steps
        row=dict(**j.result(),id=self.job["id"],scene=self.job["scene"],side=self.job["side"],goal=self.job["goal"],
            origin=self.job.get("origin","frame0"),starting_group=self.job.get("starting_group"),starting_event_count=self.job.get("starting_event_count",0),role=self.job["role"],source_policy=self.job["method"],
            checkpoint=self.job.get("checkpoint"),sha=self.job.get("sha"),ordered_event_count=len(j.events),
            teacher_steps=int(np.sum(a["execution_source"])),student_intervals=int(len(a["execution_source"])-np.sum(a["execution_source"])),
            paid_substeps=cut,peak_continuous_settle_s=self.peak_continuous_settle_s,terminated=bool(j.failure or j.passed),truncated=bool(truncated and not (j.failure or j.passed)),
            paid_decisions=len(a["substeps"])-int(self.job.get("prefix_ticks",0)))
        loc=Path(path)
        if retain or j.passed:
            if not (loc/"episode").exists():
                self.writer.save(loc/"episode",j.passed,(j.failure or {}).get("reason"),extra=dict(case_result=row,physical_config=self.cfg,mm05=True))
        write(loc/"result.json",row)
        return row


def serve():
    os.environ["MM04_CONTACT_ROOT"]=str(ROOT)
    from scripts.multimodal.mm05_cpu import bind
    bind()
    src,dst=sys.stdin.buffer,sys.stdout.buffer
    sys.stdout=sys.stderr
    world=None
    while True:
        msg=receive(src)
        if msg is None:
            from scripts.multimodal.mm04_de_native import close_resident_wrists
            close_resident_wrists()
            return
        op,*args=msg
        if op=="reset":
            world=World(args[0])
            if len(args)>1:
                from scripts.multimodal.mm05_native_cache import start
                snap=start(args[1],read_snapshot); out=world.restore(snap,True)
                world.prior_snapshot=str(args[1]);world.prior_lengths={k:len(v) for k,v in world.writer.arrays.items()}
            else:out=world.observe()
        elif op=="step": out=world.step(*args)
        elif op=="finish":out=world.finish(*args)
        elif op=="capture":
            p=args[0];snap=world.snapshot()
            snap["writer_parent"]=world.prior_snapshot
            snap["arrays"]={k:v[world.prior_lengths.get(k,0):] for k,v in snap["arrays"].items()}
            write_snapshot(p,snap);world.prior_snapshot=str(p)
            world.prior_lengths={k:len(v) for k,v in world.writer.arrays.items()};out=True
        elif op=="resume":
            snap=read_snapshot(args[0]);world=World(snap["job"]);out=world.restore(snap)
            world.prior_snapshot=str(args[0]);world.prior_lengths={k:len(v) for k,v in world.writer.arrays.items()}
        else: raise ValueError(op)
        send(dst,out)


def write_snapshot(path,value):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    temp=p.with_name("."+p.name+f".{os.getpid()}.part")
    with temp.open("wb") as f:
        if p.suffix==".zst":
            from scripts.multimodal.mm05_snapshot_codec import compress
            f.write(compress(pickle.dumps(value,protocol=5)))
        else:pickle.dump(value,f,protocol=5)
    temp.replace(p)


def read_snapshot(path):
    from collections import defaultdict
    chain=[]
    while path:
        p=Path(path)
        with p.open("rb") as f:
            if p.suffix==".zst":
                from scripts.multimodal.mm05_snapshot_codec import decompress
                value=pickle.loads(decompress(f.read()))
            else:value=pickle.load(f)
        chain.append(value);path=value.get("writer_parent")
    arrays=defaultdict(list)
    for snap in reversed(chain):
        for key,rows in snap["arrays"].items(): arrays[key].extend(rows)
    value=chain[0];value["arrays"]=arrays
    return value


if __name__=="__main__":serve()
