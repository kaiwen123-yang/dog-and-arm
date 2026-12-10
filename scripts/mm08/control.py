"""P6-v2 uses measured tool errors in the desired handle grasp frame. SI throughout."""
import numpy as np
from scipy.spatial.transform import Rotation
from p6_arm import Arm
from scripts.multimodal.mm03_adapter import CommandTeacher

def geom(arm,d):
    angle=np.rad2deg(d.qpos[arm.hinge_q])
    p,R=arm._tool_pose(d,angle)
    tcp=d.site_xpos[arm.grasp_id];T=d.site_xmat[arm.grasp_id].reshape(3,3)
    return np.r_[R.T@(p-tcp),Rotation.from_matrix(R.T@T).as_rotvec()],R
def aligned(g,scale=1.):
    return bool(max(abs(g[:2]))<=scale*.010 and np.linalg.norm(g[3:])<=scale*np.deg2rad(3))
def local(q,z,scale,rate=1.4):
    cap=np.minimum(.05,rate*.02/np.asarray(scale))
    return np.clip(q+np.clip(z,-1,1)*cap,-1,1)
def encode_local(q,y,scale,rate=1.4):
    cap=np.minimum(.05,rate*.02/np.asarray(scale))
    u=(y-q)/cap
    return np.clip(u,-1,1),np.abs(u)>1
def near_target(g,prior,lead,dt,velocity):
    c=max(0.,g[2])
    if not aligned(g):return c,0.
    if lead==0:return max(0.,c-.027*.02),.027
    speed=min(.027,np.sqrt(.18*c),velocity+.09*dt)
    return max(0.,c-lead,min(prior,c)-speed*dt),speed
class GeometricArm(Arm):
    def update(self,d,phase,fraction,raw_angle_deg=None,effective_angle_deg=None):
        if phase=="approach_arm":
            g,_=geom(self,d)
            c,v=near_target(g,getattr(self,"remaining",g[2]),self.lead,max(0.,d.time-self.time),getattr(self,"axial_v",0.))
            self.remaining,self.axial_v=c,v
            # Invert the old scalar profile, retaining the same IK, actuator limits and tool orientation.
            want=np.clip(1.-c/self.cfg["pregrasp_distance_m"],0,1)
            a,b=0.,1.
            for _ in range(22):
                u=(a+b)/2
                if u**3*(10-15*u+6*u*u)<want:a=u
                else:b=u
            fraction=(a+b)/2
        return super().update(d,phase,fraction,raw_angle_deg,effective_angle_deg)

class MeasuredTeacher(CommandTeacher):
    def after(self,d,c):
        phase=self.phase;start=self.phase_start
        dwell=getattr(self,"stable_geometry",0.)
        super().after(d,c)
        if phase!="pregrasp":return
        g,_=geom(self.arm,d)
        ok=(d.time-start>=self.cfg["phase_ramp_s"]["pregrasp"] and
            abs(g[2]-self.cfg["pregrasp_distance_m"])<=.012 and aligned(g)
            and self.arm.ik_position_error<=.002 and self.arm.ik_rotation_error<=.02)
        self.stable_geometry=dwell+self.dt if ok else 0.
        if self.phase!=phase and self.stable_geometry+1e-10<.15:
            self.events.pop();self.index-=1;self.phase_start=start;self.good_time=0.
        if self.phase==phase and self.stable_geometry+1e-10>=.15 and not self.failure:
            self.events.append(dict(phase=phase,time_s=float(d.time)))
            self.index+=1;self.phase_start=float(d.time);self.good_time=0.
def enable(w,lead):
    # Per-world subclass only. Never patch P6 globally or change the judge.
    w.teacher.__class__=MeasuredTeacher
    w.teacher.arm.__class__=GeometricArm
    w.teacher.arm.lead=lead

def feature(w,o):
    from scripts.multimodal.obs_actor import legal,language
    a=w.teacher.arm;d=w.teacher.scratch
    g,R=geom(a,d)
    task=language(w.job["side"],w.job["goal"])
    base=legal(o["p"],o["prev"],o["executor"],task,np.array(o["time"]-o["image_t"]),np.array(.02))
    # Old 0:16 contains station, parking, relative handle, door, TCP and velocities only.
    # Drop judge, shadow, timers, locked reference and its heading. Include hinge axis offset.
    hinge=R.T@(d.xanchor[a.hinge]-d.site_xpos[a.handle_id])
    return np.r_[base,o["oracle"][:16],g,hinge,0.].astype("f")

def task_decode(w,z):
    a=w.teacher.arm;d=w.teacher.scratch;mp=w.writer.mapping
    g,R=geom(a,d);ik=a.ik;ik.d.qpos[:]=d.qpos
    q=d.qpos[ik.q].copy()
    target=d.site_xpos[a.grasp_id]+R@(np.clip(z[:3],-1,1)*.01)
    rot=R@Rotation.from_rotvec(np.clip(z[3:],-1,1)*.05).as_matrix()@R.T@d.site_xmat[a.grasp_id].reshape(3,3)
    val,pos,ang=ik.solve(target,rot,q,iterations=18)
    cap=w.cfg.get("arm_joint_rate_rad_s",1.4)*.02
    failed=pos>.002 or ang>.02
    val=q if failed else q+np.clip(val-q,-cap,cap)
    return np.clip((val-mp.offset[16:22])/mp.scale[16:22],-1,1),bool(failed)

