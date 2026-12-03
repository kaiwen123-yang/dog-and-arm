"""MM06-OBS continuous draws, original 500-Hz judge and single causal analytic executor."""
from collections import Counter
from copy import deepcopy
import fcntl
import os
from pathlib import Path
import time
import xml.etree.ElementTree as ET
import mujoco as mj
import numpy as np
from learning.b0.physics import build
from learning.multimodal.judge import DoorTaskJudge
from scripts.b0.eval_contact_segments import continuous_initial
from scripts.multimodal.collect_feasibility import teacher_config
from scripts.multimodal.correction_teacher import capture_physics,restore_physics
from scripts.multimodal.mm02_physics import JUDGE_DYNAMIC,scenes
from scripts.multimodal.mm03_adapter import CommandTeacher,LocalVelocityTeacher
from scripts.multimodal.mm03_b_physics import BWriter
from scripts.multimodal.mm05_common import read,write,signature,REPO,TASKS,PUBLIC
from scripts.multimodal.mm05_native import write_snapshot,read_snapshot
from scripts.multimodal.mm03_wheel_contacts import wrap

ABI="OBS-P6-shadow-local-vxwz-2ms-20ms-v1"
STREAMS=dict(train=2026120301,development=2026120302,test=2026120303)

def draw(split,index):
    if split not in STREAMS or index<0:raise ValueError("Invalid draw")
    children=np.random.SeedSequence([STREAMS[split],int(index)]).spawn(3)
    pose,view,phys=[np.random.default_rng(x) for x in children]
    side,goal=TASKS[index%4]
    dx,dy=pose.uniform(-.04,.04,2)
    yaw=pose.uniform(-4,4)
    return dict(id=f"{split}-{index:06d}",scene="tr_nominal",split=split,draw_index=int(index),side=side,goal=goal,
        perturbation=dict(dx=float(dx),dy=float(dy),yaw=float(yaw)),panel_rgb=view.uniform(.25,.85,3).tolist(),
        floor_rgb=view.uniform(.55,.82,3).tolist(),floor_seed=int(view.integers(2**31)),
        light=float(view.uniform(.87,1.13)),physics_stream=int(phys.integers(2**31)),physics_recipe="nominal",
        role="teacher",method="analytic-P6",look="baseline",size=128)


def legacy_draw(scene,side,goal):
    return dict(id=f"legacy-{scene}-{side}{goal}",scene=scene,split="legacy",side=side,goal=goal,
                role="formal",method="unspecified",legacy=True,size=128,look="baseline")


def prepare_plant(root,side,goal):
    folder=root/"B/native-models";folder.mkdir(parents=True,exist_ok=True)
    blob=folder/(side+".mjb")
    with (folder/(side+".lock")).open("a") as stream:
        fcntl.flock(stream,fcntl.LOCK_EX)
        if not blob.exists():
            path=folder/(side+".xml")
            cfg=teacher_config(side,goal,dict(id="tr_nominal",perturbation={}))
            ref=build(cfg,path);tree=ET.parse(path);xml=tree.getroot()
            compiler=xml.find("compiler")
            for el in xml.findall(".//asset/mesh"):
                el.set("file",str((REPO/"sim/scenes"/compiler.get("meshdir","")/el.get("file")).resolve()))
            asset=xml.find("asset")
            ET.SubElement(asset,"texture",dict(name="obs_floor",type="2d",builtin="checker",width="64",height="64",
                                               rgb1=".65 .65 .65",rgb2=".75 .75 .75"))
            ET.SubElement(asset,"material",dict(name="obs_floor_mat",texture="obs_floor",texrepeat="8 8",texuniform="true",reflectance="0"))
            xml.find(".//geom[@name='preview_floor']").set("material","obs_floor_mat")
            m=mj.MjModel.from_xml_string(ET.tostring(xml,encoding="unicode"))
            verified=("body_mass","body_inertia","jnt_range","qpos0","key_qpos","dof_damping","dof_frictionloss",
                      "actuator_gainprm","actuator_biasprm","actuator_trnid","actuator_forcerange","geom_friction","eq_data")
            if not all(np.array_equal(getattr(m,k),getattr(ref,k)) for k in verified):raise ValueError("Visual model changed physics")
            temp=folder/(side+".tmp.mjb");mj.mj_saveModel(m,str(temp),None);temp.replace(blob)
            write(folder/(side+".json"),dict(verified_arrays=verified,dt=m.opt.timestep,nu=m.nu,nq=m.nq,nv=m.nv))
    return mj.MjModel.from_binary_path(str(blob))


def appearance(m,job):
    m.geom("door_single_panel").rgba[:3]=job["panel_rgb"]
    m.light_diffuse[:]*=job["light"]
    tex=m.texture("obs_floor");start=int(tex.adr[0]);w=int(tex.width[0]);h=int(tex.height[0])
    rng=np.random.default_rng(job["floor_seed"])
    tile=rng.uniform(-.075,.075,(8,8,1))
    pixels=np.uint8(255*np.clip(np.asarray(job["floor_rgb"])[None,None,:]+np.tile(tile,(h//8,w//8,1)),0,1))
    m.tex_data[start:start+h*w*3]=pixels.ravel()


class World:
    def __init__(self,root,job):
        self.root=Path(root);self.job=job.copy()
        if not self.root.is_absolute() or mj.__version__!="3.3.0":raise ValueError("Explicit root and native MuJoCo 3.3.0 required")
        if job["split"]=="test" and not (self.root/"F/frozen.json").is_file():raise ValueError("New test is sealed")
        if job.get("legacy"):
            if job.get("role") in ("teacher","train","dagger"):
                raise ValueError("Legacy regression conditions cannot enter training")
            catalog=scenes() if job["scene"] in PUBLIC else read(self.root/"F/heldout-open.json")["scenes"]
            scene=catalog[job["scene"]];self.cfg=teacher_config(job["side"],job["goal"],scene)
            self.m=build(self.cfg)
        else:
            scene=dict(id="tr_nominal",split=job["split"],perturbation=job["perturbation"],panel_rgb=job["panel_rgb"])
            self.cfg=teacher_config(job["side"],job["goal"],scene)
            self.m=prepare_plant(self.root,job["side"],job["goal"]);appearance(self.m,job)
        m=self.m;self.d,_,self.initial=continuous_initial(m,self.cfg,None)
        self.j=DoorTaskJudge(m,self.cfg,job["side"],job["goal"]);self.j.meter=wrap(self.j.meter,self.root)
        self.teacher=CommandTeacher(m,self.d,self.cfg);self.actual=LocalVelocityTeacher(m,self.d,self.cfg)
        from scripts.multimodal.obs_look import WristSensors
        sensor=WristSensors(m,self.cfg["handle_site"],scene.get("panel_rgb"),int(job.get("size",128)))
        self.writer=BWriter(m,self.cfg,scene,job["side"],job["goal"],job["id"],"OBS",sensors=sensor)
        self.writer.meta.update(schema="MM06-OBS-native-analytic-v1",image_size=[job.get("size",128)]*2,source="teacher" if job.get("role") in ("teacher","prefix") else "pure",
                                source_policy=job["method"],executor=ABI,draw=job,initial=self.initial)
        self.prev=np.zeros(23,np.float32);self.obs=None;self.label=None;self.tick=0
        self.force_integral=0.;self.force_square=0.;self.overforce=0;self.max_tcp=0.;self.unloaded=0;self.max_joint=0.
        self.shadow_failure_step=None;self.native_s=0.;self.peak_settle=0.;self.origin=0;self.origin_decisions=0
        self.source_counts=Counter();self.start=time.monotonic();self.settled_saved=False

    def observe(self):
        if self.obs is not None:return self.obs
        d,w,j,sh=self.d,self.writer,self.j,self.teacher
        p,image=w.boundary(d.time,d.qpos,d.qvel);stamp=w.arrays["image_t"][-1]
        done=bool(j.failure or j.passed)
        self.label=None if done else sh.before(d)
        if not done and self.label is None:raise ValueError("Missing actual control boundary")
        sd=w.sensors.scratch;b=self.m.body("m1_base_link").id;R=sd.xmat[b].reshape(3,3)
        yaw=np.arctan2(R[1,0],R[0,0]);ey=np.arctan2(np.sin(j.yaw-yaw),np.cos(j.yaw-yaw))
        xy=(np.r_[j.station-d.qpos[:2],0.]@R)[:2]
        park=(np.r_[j.parking-d.qpos[:2],0.]@R)[:2];handle=(sd.site_xpos[j.handle]-sd.xpos[b])@R
        obj=np.asarray(w.arrays["object_state"][-1])
        oracle=np.r_[xy,np.sin(ey),np.cos(ey),park,handle,obj,sd.xmat[b].reshape(3,3)[:,0]@d.qvel[:3],
            np.linalg.norm(d.qvel[:2]),j.i/12,sh.index/13,j.ready*.002,sh.good_time,
            (np.r_[sh.ref_xy-d.qpos[:2],0.]@R)[:2],np.sin(sh.ref_yaw-yaw),np.cos(sh.ref_yaw-yaw),float(j.goal)/25].astype("f")
        if len(oracle)!=25:raise ValueError(("Oracle ABI",len(oracle)))
        executor=np.r_[self.actual.request,self.actual.integral,self.actual.stance_yaw].astype("f")
        expert=np.zeros(9,np.float32);valid=False;lowok=False;reason="absorbing_terminal"
        if self.label is not None:
            expert=np.r_[sh.request,self.label.raw[16:]].astype("f");lowok=bool(np.max(np.abs(self.label.raw[:16]))<=1+1e-8)
            reason=sh.failure or ("ik_residual" if sh.arm.ik_position_error>.002 or sh.arm.ik_rotation_error>.02 else
                "high9_out_of_range" if np.any(np.abs(expert[2:])>1+1e-8) or not np.isfinite(expert).all() else "valid")
            if self.job.get("look","baseline")!="baseline":
                from scripts.multimodal.obs_look import teacher_high
                expert=teacher_high(self,expert)
            if reason=="valid" and (not np.isfinite(expert).all() or np.max(np.abs(expert[2:]))>1+1e-7):
                reason="observation_high9_nonfinite_or_out_of_range"
            valid=reason=="valid"
        self.obs=dict(p=p,prev=self.prev.copy(),time=float(d.time),image=image if abs(d.time-stamp)<1e-8 else None,image_t=stamp,
             oracle=oracle,executor=executor,expert=expert.astype("f"),expert_valid=bool(valid),high9_valid=bool(valid),
             shadow_low16_valid=lowok,executor_feasible=None,invalid_reason=reason,phase=j.i,steps=j.steps,tick=self.tick,
             object=obj,done=done,success=j.passed,failure=j.failure,teacher_phase=sh.phase,teacher_failure=sh.failure)
        return self.obs

    def step(self,high9,source="student"):
        o=self.observe();w,j,d,sh=self.writer,self.j,self.d,self.teacher
        if o["done"]:raise ValueError("Step after terminal")
        cmd=np.asarray(high9,np.float64)
        if cmd.shape!=(9,) or not np.isfinite(cmd).all():raise ValueError("Nonfinite high request")
        request=np.clip(cmd[:2],-self.actual.bounds,self.actual.bounds)
        raw=np.r_[self.actual.update(sh.scratch,request,emit=True),cmd[2:]]
        if self.job.get("role")=="p6-original-diagnostic":
            raw=sh.original_boundary_label.raw.copy()
        feasible=bool(np.all(np.abs(raw)<=1+1e-8) and np.allclose(request,cmd[:2],atol=1e-8,rtol=0))
        act=np.clip(raw,-1.,1.);m=w.mapping;physical=m.offset+m.scale*act;servo=physical*m.finger_factor
        w.action(raw,act,physical,j.phase,o["high9_valid"])
        a=w.arrays
        for k,v in dict(oracle=o["oracle"],executor=o["executor"],expert9=o["expert"],high9_valid=o["high9_valid"],
            shadow_low16_valid=o["shadow_low16_valid"],actual_executor_feasible=feasible,
            invalid_reason=o["invalid_reason"],judge_phase=j.i,shadow_phase=sh.index,high9_requested=cmd.astype("f"),
            high9_applied=np.r_[request,act[16:]].astype("f"),execution_source=int(source=="teacher")).items():a[k].append(v)
        self.source_counts[source]+=1;start=time.perf_counter()
        for sub in range(10):
            if sub:
                sh.before(d)
                self.actual.update(sh.scratch,request,emit=False)
            q,v=d.qpos.copy(),d.qvel.copy();d.ctrl[m.actuator_ids]=servo+d.qfrc_bias[m.dof]*m.bias_gain
            mj.mj_step(self.m,d);c=j.observe(d,q,v,return_wheel_slip=sh.needs_wheel_slip);sh.after(d,c)
            w.substep(d.ctrl[m.actuator_ids],c.finger_normal)
            f=j.last["net_door_n"];self.force_integral+=.002*f;self.force_square+=.002*f*f;self.overforce+=int(f>6.)
            self.max_tcp=max(self.max_tcp,j.last["tcp_handle_m"]);self.unloaded+=int(not c.supported.all())
            self.max_joint=max(self.max_joint,float(np.max(np.abs(d.actuator_force))))
            if j.last["phase"]=="settle":self.peak_settle=max(self.peak_settle,j.last["continuous_ready_s"])
            if sh.failure and self.shadow_failure_step is None:self.shadow_failure_step=j.steps
            if j.failure or j.passed:break
        self.native_s+=time.perf_counter()-start
        self.prev=act.astype("f");self.tick+=1;self.obs=None
        return self.observe()

    def snapshot(self):
        if self.obs is None:self.observe()
        if self.obs["done"]:raise ValueError("Absorbing terminal requires no continuation snapshot")
        names=("prev","tick","obs","label","force_integral","force_square","overforce","max_tcp","unloaded","max_joint",
               "peak_settle","shadow_failure_step","source_counts","native_s","origin","origin_decisions")
        return dict(abi=ABI,draw=self.job,physics=capture_physics(self.m,self.d),
            judge=deepcopy({k:getattr(self.j,k) for k in JUDGE_DYNAMIC}),shadow=self.teacher.snapshot(pending_boundary=True),
            original_label=self.teacher.original_boundary_label,actual=(self.actual.request.copy(),self.actual.integral,self.actual.stance_yaw),
            world={k:getattr(self,k) for k in names},arrays=self.writer.arrays,phases=self.writer.phases,last_image=self.writer.last_image)

    def restore(self,s,as_start=False):
        if s["abi"]!=ABI or any(s["draw"].get(k)!=self.job.get(k) for k in ("split","draw_index","scene","side","goal","look","size")):
            raise ValueError("Unmatched actual/teacher/sensor ABI")
        self.d=restore_physics(self.m,s["physics"]);self.j.__dict__.update(deepcopy(s["judge"]))
        self.teacher.restore(s["shadow"]);self.teacher.original_boundary_label=s["original_label"]
        self.actual.request,self.actual.integral,self.actual.stance_yaw=deepcopy(s["actual"])
        for k,v in s["world"].items():setattr(self,k,deepcopy(v))
        self.writer.arrays=deepcopy(s["arrays"]);self.writer.phases=list(s["phases"]);self.writer.last_image=s["last_image"]
        if as_start:self.origin=self.j.steps;self.origin_decisions=self.tick
        return self.obs

    def finish(self,path,truncated=False):
        path=Path(path);j=self.j;w=self.writer;t=float(self.d.time)
        phase=np.asarray(w.arrays["judge_phase"]);valid=np.asarray(w.arrays["high9_valid"])
        by={str(i):dict(queried=int(np.sum(phase==i)),valid=int(np.sum(valid&(phase==i)))) for i in np.unique(phase)}
        row=dict(**j.result(),id=self.job["id"],scene=self.job["scene"],side=self.job["side"],goal=self.job["goal"],role=self.job["role"],
            method=self.job["method"],source_policy=self.job["method"],draw=self.job,origin="frame0" if not self.origin else "restored_suffix",
            paid_substeps=j.steps-self.origin,paid_decisions=self.tick-self.origin_decisions,teacher_steps=self.source_counts["teacher"],
            ordered_event_count=len(j.events),truncated=bool(truncated and not j.passed and not j.failure),terminated=bool(j.passed or j.failure),
            first_shadow_failure_step=self.shadow_failure_step,shadow_failure=self.teacher.failure,validity_by_phase=by,
            shadow_low16_invalid=int(np.sum(~np.asarray(w.arrays["shadow_low16_valid"]))),
            actual_executor_infeasible=int(np.sum(~np.asarray(w.arrays["actual_executor_feasible"]))),force_rms_N=(self.force_square/max(t,.002))**.5,
            force_impulse_Ns=self.force_integral,force_over_6N_s=self.overforce*.002,max_tcp_error_m=self.max_tcp,
            missing_support_s=self.unloaded*.002,peak_actuator_load=self.max_joint,peak_continuous_settle_s=self.peak_settle,
            native_s=self.native_s,render_s=w.image_wall_s,executor=ABI,net_force_censored_at_first_failure=bool(j.failure and j.last["net_door_n"]>6))
        ts=time.perf_counter();meta=w.save(path/"episode",j.passed,(j.failure or {}).get("reason"),extra=dict(mm05=True,case_result=row))
        row.update(io_s=time.perf_counter()-ts,wall_s=time.monotonic()-self.start,labels=meta["bc_labels"],frames=meta["frames"])
        write(path/"result.json",row);return row

    def close(self):self.writer.sensors.close()
