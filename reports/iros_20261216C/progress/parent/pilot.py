"""Local full-body P6 engineering stress test. No hardware, network, D54, training or blind split.
Run with python -B pilot.py --source CHECKOUT --out NEW_FOLDER --workers 4
The source must have the existing P6 meshes prepared. The common P6 teacher uses true geometry.
"""
import os
for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[name]="1"
import argparse
import contextlib
from concurrent.futures import ProcessPoolExecutor,as_completed
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch
import numpy as np
import mujoco as mj
from scenarios import cases,design,torque,DT
from feedback import Feedback,estimate

HERE=Path(__file__).resolve().parent


def digest(b):
    return hashlib.sha256(b).hexdigest()


def stamp():
    return digest(b"".join((HERE/n).read_bytes().replace(b"\r\n", b"\n") for n in ("scenarios.py","feedback.py","pilot.py")))


def identity(z):
    return f"{z['env']['slot']:02d}-{z['profile']}-{z['law']}"


def leg_map(m,d):
    root=m.body("m1_base_link").id
    rot=d.xmat[root].reshape(3,3)
    A=np.zeros((12,3))
    jac=np.zeros((3,m.nv))
    for i in range(4):
        joint=m.joint(int(m.actuator_trnid[4*i+3,0]))
        p=d.xanchor[joint.id]-.096*rot[:,2]
        x,y,z=rot.T@(p-d.xpos[root])
        mj.mj_jac(m,d,jac,None,p,int(joint.bodyid[0]))
        dofs=m.jnt_dofadr[m.actuator_trnid[4*i:4*i+3,0]]
        A[i*3:i*3+3]=np.linalg.solve(rot.T@jac[:,dofs],np.array([[0.,-z,0.],[0.,0.,z],[-1.,x,-y]]))
    return A


class Driver:
    source="native MuJoCo mj_step with independent external door torque"
    def __init__(self,case):
        self.e=case["env"]
        self.profile=case["profile"]
        self.ctrl=Feedback(case["law"])
        self.k=0
        self.start=None
        self.phase=None
        self.marks={}
        self.rng=np.random.default_rng(self.e["blind_sensor_seed"])
        self.tau=[]
        self.jac=np.empty((3,31))
        self.truth=[]
        self.pred=[]
        self.delay=[]
        self.stream=hashlib.sha256()
        self.peak_after=None
        self.impulse=0.
        self.max_abs=0.

        self.first_change=None
        self.samples=[]

        self.max_load_at_release=0.
        self.at_change=[]
        self.peak_loaded=0.
        self.peak_speed=0.


    def bind(self,m):
        self.dof=int(m.joint("door_single_hinge").dofadr[0])
        self.qid=int(m.joint("door_single_hinge").qposadr[0])
        self.tcp=m.site("p4_grasp").id
        self.hand=m.site("door_single_back_handle").id
        self.body=m.body("m1_base_link").id
        assert (m.nq,m.nv,m.nu,m.neq)==(32,31,23,1) and m.opt.timestep==DT
        assert all(m.joint(int(j)).name==f"piper_joint{i+1}" for i,j in enumerate(m.actuator_trnid[16:22,0]))
        self.inertia=float(m.dof_M0[self.dof])
        assert abs(self.inertia-2.864512*self.e["mass_scale"])<1.e-9
        self.scratch=mj.MjData(m)
        mj.mj_resetDataKeyframe(m,self.scratch,m.key("home").id)
        mj.mj_forward(m,self.scratch)
        self.gain=leg_map(m,self.scratch)
        self.legs=np.array([i for i in range(16) if i%4!=3])
        self.offset=np.zeros(12)
        self.off=self.e["onset"]+self.e["ramp"]+self.e["duration"]

    def step(self,m,d):
        if self.phase=="open" and self.start is None:
            self.start=self.k
        k=None if self.start is None else self.k-self.start
        if self.k%10==0 and self.k:
            if len(self.tau)!=10 or len(self.truth)!=10:
                raise RuntimeError("incomplete period")
            # Score from the previous ten 2ms samples. No contact force or future state
            # is passed to the feedback routine.
            self.scratch.qpos[:]=d.qpos
            mj.mj_kinematics(m,self.scratch)
            mj.mj_comPos(m,self.scratch)
            mj.mj_jacSite(m,self.scratch,self.jac,None,self.tcp)
            force=estimate(self.jac[:,22:28],np.mean(self.tau,axis=0))
            true=np.mean(self.truth,axis=0)
            self.tau.clear()
            self.truth.clear()
            self.delay.append(force+self.rng.normal(0,self.e['sigma_N'],3)+np.array([self.e["bias_N"],0.,0.]))
            noisy=self.delay[max(0,len(self.delay)-1-self.e["delay"])]
            R=self.scratch.xmat[self.body].reshape(3,3)
            lever=R.T@(self.scratch.site_xpos[self.tcp]-self.scratch.xpos[self.body])
            enabled=self.phase in ("open","hold")
            self.ctrl.advance(noisy,enabled,lever,R)
            self.offset=self.gain@self.ctrl.pose
            if enabled:
                self.pred.append([self.k,np.linalg.norm(force-true),np.linalg.norm(noisy-true)])
        if np.any(self.offset):
            d.ctrl[self.legs]+=self.offset
        if self.first_change is None and (np.any(self.offset) or np.any(self.ctrl.shift)):
            self.first_change=self.k
        if k is not None:
            if k in (0,self.e["onset"],self.off):
                self.marks[str(k)]=self.stream.hexdigest()
            ext=torque(self.e,self.profile,k)
            self.max_abs=max(abs(ext),self.max_abs)
            self.impulse+=ext*DT
        else:
            ext=0.
        self.stream.update(d.qpos.tobytes())
        self.stream.update(d.qvel.tobytes())
        self.stream.update(d.ctrl.tobytes())
        # Undo bias before forming the PD residual. Kinematics are expressed in
        # the simulation's world frame. This is a diagnostic proxy, not a hardware observation.
        kp=m.actuator_gainprm[16:22,0]
        kd=-m.actuator_biasprm[16:22,2]
        target=d.ctrl[16:22]-d.qfrc_bias[22:28]/kp
        self.tau.append(kp*(d.qpos[23:29]-target)+kd*d.qvel[22:28])
        previous=float(d.qfrc_applied[self.dof])
        d.qfrc_applied[self.dof]=previous+ext
        try:
            mj.mj_step(m,d)
        finally:
            d.qfrc_applied[self.dof]=previous
        self.k+=1

    def observe(self,m,d,t,q,v,target,phase,contacts):
        self.truth.append(contacts.hand_force.copy())
        if self.start is None:return
        k=self.k-1-self.start
        net=float(np.linalg.norm(contacts.door_force))
        gap=float(1000*np.linalg.norm(d.site_xpos[self.tcp]-d.site_xpos[self.hand]))
        if phase=="release":self.max_load_at_release=max(net,self.max_load_at_release)
        if phase in ("open","hold"):
            self.peak_loaded=max(self.peak_loaded,net)
            self.peak_speed=max(self.peak_speed,abs(float(v[self.dof])))
        if k in (self.e["onset"]-1,self.off-1,self.off,self.off+9,self.off+49,self.off+149):
            self.at_change.append([k,net,gap,float(q[self.qid]),float(v[self.dof]),*self.ctrl.force.tolist()])
        if self.off<=k<self.off+150:
            if self.peak_after is None:self.peak_after=[0.,0.,0.,0]
            w=self.peak_after
            w[0]=max(w[0],net);w[1]=max(w[1],gap)
            w[2]=max(w[2],float(abs(v[self.dof])));w[3]+=1
        if phase in ("open","hold") and (k%5==0 or net>6 or gap>5):
            self.samples.append([k,net,gap,float(q[self.qid]),float(v[self.dof]),
                *self.ctrl.force.tolist(),*self.ctrl.shift.tolist(),*self.ctrl.pose.tolist()])


def configure(root):
    for path in [root,root/"scripts"]:
        if str(path) not in sys.path:sys.path.insert(0,str(path))
    import p6_single_door as p6
    if Path(p6.__file__).resolve().parent!=root/"scripts":
        raise ValueError("unexpected P6 source")
    if mj.__version__!="3.3.0":
        raise ValueError("Use the same MuJoCo 3.3.0")
    return p6


def evaluate(root,case):
    p6=configure(root)
    orig=p6.build
    driver=Driver(case)
    e=case["env"]
    cfg=p6.settings("push",1)
    cfg["perturbation"]={k:e[k]for k in ["dx","dy","wheel_mu","finger_mu"]}
    cfg["perturbation"]["yaw"]=e["yaw_deg"]

    def build(conf):
        m=orig(conf)
        leaf=m.body("door_single_leaf").id
        idx=int(m.joint("door_single_hinge").dofadr[0])
        if e["mass_scale"]!=1.:
            m.body_mass[leaf]*=e["mass_scale"]
            m.body_inertia[leaf]*=e["mass_scale"]
            mj.mj_setConst(m,mj.MjData(m))
        m.dof_frictionloss[idx]=e["friction_Nm"]
        m.dof_damping[idx]=e["damping_Nms"]
        driver.bind(m)
        return m

    class Arm(p6.Arm):
        def update(self,data,phase,*args,**kwargs):
            driver.phase=phase
            return super().update(data,phase,*args,**kwargs)

        def _tool_pose(self,*args,**kwargs):
            p,R=super()._tool_pose(*args,**kwargs)
            return p+driver.ctrl.shift,R

    with tempfile.TemporaryDirectory(prefix="p6_")as tmp,patch.object(p6,"build",build),contextlib.redirect_stdout(io.StringIO()):
        d=Path(tmp)
        p6.run(cfg,d,False,False,False,step_observer=driver.observe,integrator=driver,arm_factory=Arm)
        r=json.loads((d/"summary.json").read_bytes())
    assert r["physics_steps"]==driver.k and not any(r["warnings"])
    z=dict(name=identity(case),env=e["slot"],profile=case["profile"],law=case["law"],
           code=stamp(),pass_p6=r["stage_pass"],failure=r["failure"],last=r["last_phase"],
           events=[(x['phase'],round(x['time_s'],5))for x in r['events']],
           steps=driver.k,opening=driver.start,off_tick=driver.off,
           applied_peak_Nm=driver.max_abs,applied_impulse_Nms=driver.impulse,
           post300=driver.peak_after,change_samples=driver.at_change,peak_loaded_N=driver.peak_loaded,
           peak_door_speed=driver.peak_speed,marks=driver.marks,digest=driver.stream.hexdigest(),
           initial=digest(np.array(r['initial_qpos'],dtype='f8').tobytes()),
           hinge_inertia=driver.inertia,door_deg=r["final_deg"],
           peak_N=r["max_door_force_N"],tcp_mm=1000*r["max_grip_error_m"],
           drift_mm=1000*r["max_base_drift_m"],tilt_deg=r["max_tilt_deg"],
           release_peak_N=driver.max_load_at_release,
           arm_min_rad=min(w["min_margin_rad"] for w in r["arm_joint_limit_min"].values()),
           request_start=driver.first_change,shift_peak_mm=driver.ctrl.peak_shift*1e3,
           pose_peak=driver.ctrl.peak_pose.tolist(),loaded_windows=len(driver.pred),
           mean_error_N=np.mean(np.array(driver.pred)[:,1:],axis=0).tolist() if driver.pred else None,
           load_frames_digest=digest(np.asarray(driver.samples,dtype="<f8").tobytes()))
    return z


def run_one(args):
    root,dest,c=args
    f=dest/(identity(c)+".json")
    if f.exists():raise FileExistsError(f)
    z=evaluate(root,c)
    pending=f.with_suffix(".pending")
    with pending.open("x",encoding="utf8") as stream:
        json.dump(z,stream,allow_nan=False,sort_keys=True)
        stream.flush()
        os.fsync(stream.fileno())
    pending.replace(f)
    return z["name"],z["pass_p6"],z["failure"],z["opening"]


def nominal():
    e=dict(design()[0],slot=99,mass_scale=1.,friction_Nm=.1,damping_Nms=.3,
           wheel_mu=1.,finger_mu=1.,dx=0.,dy=0.,yaw_deg=0.,delay=0,sigma_N=0.,bias_N=0.)
    return dict(env=e,profile="quiet",law="p6")


if __name__=="__main__":
    if not __debug__:raise RuntimeError("enable assertions")
    p=argparse.ArgumentParser()
    p.add_argument("--source",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--workers",type=int,default=3)
    p.add_argument("--nominal",action="store_true")
    opt=p.parse_args()
    opt.out.mkdir(parents=True,exist_ok=True)
    plan=[nominal()] if opt.nominal else cases()
    jobs=[(opt.source.resolve(),opt.out.resolve(),case) for case in plan]
    with ProcessPoolExecutor(max_workers=opt.workers)as pool:
        for f in as_completed([pool.submit(run_one,k)for k in jobs]):
            print(*f.result(),flush=True)
