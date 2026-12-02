"""Batched complete-plant Warp integration with the native local-task controls and failure tests."""
import pickle
import time
import numpy as np
import torch
import mujoco as mj
import mujoco_warp as mw
import warp as wp

from learning.b0.physics import ActionMap,build
from scripts.multimodal.mm04_b_native import case
from scripts.multimodal.mm02_physics import scenes
from scripts.multimodal.collect_feasibility import teacher_config
from scripts.multimodal.correction_teacher import P6CorrectionTeacher
from scripts.b0.eval_contact_segments import continuous_initial
from learning.multimodal.judge import DoorTaskJudge
from learning.multimodal.sensors import RobotSensors
from scripts.multimodal.mm05_common import ROOT,TRAIN


@wp.kernel
def servo_control(target:wp.array2d(dtype=float),bias:wp.array2d(dtype=float),
                 ids:wp.array(dtype=int),dof:wp.array(dtype=int),gain:wp.array(dtype=float),ctrl:wp.array2d(dtype=float)):
    w,j=wp.tid()
    ctrl[w,ids[j]]=target[w,j]+bias[w,dof[j]]*gain[j]

@wp.kernel
def contact_loads(nacon:wp.array(dtype=int),world:wp.array(dtype=int),geoms:wp.array(dtype=wp.vec2i),
                  category:wp.array2d(dtype=int),force:wp.array(dtype=wp.spatial_vector),
                  metrics:wp.array2d(dtype=float),cut:float):
    i=wp.tid()
    if i>=nacon[0]:return
    w=world[i]
    g=geoms[i]
    typ=category[g[0],g[1]]
    normal=force[i][0]
    if normal<=0.0:return
    if typ>=0 and typ<4: wp.atomic_add(metrics,w,typ,normal)
    elif typ==4 and normal>cut:wp.atomic_max(metrics,w,4,normal)


def tv(a,dtype=None):return torch.as_tensor(np.ascontiguousarray(a),device="cuda",dtype=dtype)


class Worlds:
    def __init__(self,indices,scene,side,rng):
        self.indices=list(indices);self.n=len(indices);self.scene=scene;self.side=side;self.rng=rng
        self.eligible=[i for i in range(40) if (case(i,"train")["scene"],case(i,"train")["side"])==(scene,side)]
        self.cfg=teacher_config(side,15,scenes()[scene]);self.m=build(self.cfg);self.a=ActionMap(self.m)
        self.g=mw.put_model(self.m);self.d=mw.make_data(self.m,nworld=self.n,nconmax=160,njmax=480)
        self.t={k:wp.to_torch(getattr(self.d,k)) for k in ("qpos","qvel","actuator_force","qfrc_bias","ctrl","time","qacc_warmstart","act","qfrc_applied","xfrc_applied","mocap_pos","mocap_quat","eq_active","overflow","nefc") if getattr(self.d,k,None) is not None and getattr(self.d,k).size}
        self.meter=DoorTaskJudge(self.m,self.cfg,side,15).meter
        self.judge=DoorTaskJudge(self.m,self.cfg,side,15)
        m=self.m;meter=self.meter
        table=np.full((m.ngeom,m.ngeom),-1,np.int32)
        for i in range(m.ngeom):
            for j in range(i,m.ngeom):
                if not (meter.robot[i] or meter.robot[j]):continue
                robot,other=(i,j) if meter.robot[i] else (j,i)
                body=m.geom_bodyid[robot]
                cat=4
                if other==meter.floor and body in meter.wheels:cat=meter.wheels[body]
                elif meter.is_door[other] and meter._door_pair(robot,other)[1] is not None:cat=-1
                table[i,j]=table[j,i]=cat
        self.table=wp.array(table,dtype=int);self.contact_ids=wp.array(np.arange(self.d.naconmax,dtype=np.int32),dtype=int)
        self.forces=wp.empty(self.d.naconmax,dtype=wp.spatial_vector);self.metrics=wp.zeros((self.n,5),dtype=float)
        self.load=wp.to_torch(self.metrics)
        self.ids=tv(self.a.actuator_ids,torch.long);self.dof=tv(self.a.dof,torch.long);self.qids=tv(self.a.q,torch.long)
        self.offset,self.scale,self.factor,self.gain=[tv(a,torch.float32) for a in (self.a.offset,self.a.scale,self.a.finger_factor,self.a.bias_gain)]
        self.fq=m.joint("piper_joint8").qposadr.item() if 'piper_joint8' in [m.joint(i).name for i in range(m.njnt)] else None
        sensors=RobotSensors(m,self.cfg["handle_site"]);self.fq,self.fv=sensors.finger2_q,sensors.finger2_v;sensors.close()
        self.armq=tv(self.judge.arm_q,torch.long);self.bounds=tv(self.judge.ranges,torch.float32)
        self.effort=tv(self.judge.effort,torch.float32)
        self.warnmask=int(mw.OverflowType.ALL & ~(mw.OverflowType.ITERATIONS|mw.OverflowType.LS_ITERATIONS))
        self.target=torch.zeros((self.n,23),device="cuda")
        self.kernel_args=(wp.from_torch(self.target),self.d.qfrc_bias,wp.array(self.a.actuator_ids,dtype=int),
            wp.array(self.a.dof,dtype=int),wp.array(self.a.bias_gain,dtype=float),self.d.ctrl)
        self.hist=torch.zeros(self.n,10,52,device="cuda");self.past=torch.zeros(self.n,10,23,device="cuda")
        self.prev=torch.zeros(self.n,23,device="cuda");self.arm=torch.zeros(self.n,7,device="cuda")
        self.unload=torch.zeros(self.n,dtype=torch.int32,device="cuda");self.age=torch.zeros(self.n,23,dtype=torch.int32,device="cuda")
        self.tick=torch.zeros(self.n,dtype=torch.long,device="cuda");self.which=torch.zeros_like(self.tick)
        self.startyaw=torch.zeros(self.n,device="cuda");self.stop=torch.zeros(self.n,3,device="cuda")
        self.stopping=torch.zeros(self.n,dtype=torch.bool,device="cuda")
        self.teachers={};self.cpu=mj.MjData(m)
        self.sources={i:dict(np.load(ROOT/f"F/low-starts/{i:02d}.npz")) for i in self.eligible}
        self.armids=set()
        self.series={};self.graph=None
        self.teacher_readback=None
        from scripts.multimodal.mm05_common import REPO,read,digest
        receipt=ROOT/"F/performance/mm05-warp-readback.json"
        if receipt.is_file():
            verified=read(receipt)
            if verified["exact"] and verified["source"]==digest(REPO/"scripts/multimodal/mm05_warp_teacher.py"):
                from scripts.multimodal.mm05_warp_teacher import TeacherReadback
                self.teacher_readback=TeacherReadback(self.m,self.d)
        self.reset(range(self.n))

    def pose(self):
        q=self.t["qpos"][:,3:7];w,x,y,z=q.unbind(1)
        roll=torch.atan2(2*(w*x+y*z),1-2*(x*x+y*y));pitch=torch.asin((2*(w*y-z*x)).clamp(-1,1))
        yaw=torch.atan2(2*(w*z+x*y),1-2*(y*y+z*z))
        heading=torch.stack((1-2*(y*y+z*z),2*(x*y+w*z),2*(x*z-w*y)),1)
        gravity=torch.stack((2*(w*y-x*z),-2*(w*x+y*z),2*(x*x+y*y)-1),1)
        vel=self.t["qvel"];fv=(heading*vel[:,:3]).sum(1);yawrate=(-gravity*vel[:,3:6]).sum(1)
        return roll,pitch,yaw,gravity,fv,yawrate

    def proprio(self):
        pos=self.t["qpos"][:,self.qids].clone();vel=self.t["qvel"][:,self.dof].clone()
        pos[:,-1]-=self.t["qpos"][:,self.fq];vel[:,-1]-=self.t["qvel"][:,self.fv]
        return torch.cat((pos,vel,self.pose()[3],self.t["qvel"][:,3:6]),1)

    def reset(self,indices):
        ids=list(indices)
        if not ids:return
        selected=self.rng.choice(self.eligible,len(ids));src=[self.sources[int(i)] for i in selected]
        mask=torch.zeros(self.n,dtype=torch.bool,device="cuda");mask[ids]=True
        # Retain the preceding solve's bias in unaffected live environments.
        prior=self.t["qfrc_bias"].clone();warm=self.t["qacc_warmstart"].clone()
        mw.reset_data(self.g,self.d,reset=wp.from_torch(mask,dtype=wp.bool))
        for k in ("qpos","qvel","act","ctrl","qacc_warmstart","qfrc_applied","xfrc_applied","mocap_pos","mocap_quat","eq_active","time"):
            if k in self.t:self.t[k][ids]=tv(np.stack([s[k] for s in src]),self.t[k].dtype)
        mw.forward(self.g,self.d)
        prior[ids]=tv(np.stack([s["qfrc_bias"] for s in src]),prior.dtype);self.t["qfrc_bias"].copy_(prior)
        warm[ids]=tv(np.stack([s["qacc_warmstart"] for s in src]),warm.dtype);self.t["qacc_warmstart"].copy_(warm)
        for k,field in (("hist","hist"),("past","past"),("prev","previous"),("arm","arm"),("age","age"),("unload","unloaded")):
            v=getattr(self,k);v[ids]=tv(np.stack([s[field] for s in src]),v.dtype)
        self.which[ids]=tv(selected,torch.long);self.tick[ids]=0;self.stopping[ids]=False
        self.startyaw[ids]=self.pose()[2][ids]
        for k,index in zip(ids,selected):
            self.teachers.pop(k,None);self.armids.discard(k)
            if int(index)//8==3:
                cfg=teacher_config(self.side,case(int(index),"train")["goal"],scenes()[self.scene])
                initial,_,_=continuous_initial(self.m,cfg,None)
                teacher=P6CorrectionTeacher(self.m,initial,cfg)
                with (ROOT/f"F/low-starts/{index:02d}.pkl").open("rb") as f:state=pickle.load(f)
                scratch=state["scratch"]
                if np.any(scratch["warning_number"]): raise ValueError("Nonzero source scratch solver warning")
                # Native 3.3 and the isolated Warp dependency have different warning enum sizes.
                scratch["warning_number"]=np.zeros_like(initial.warning.number)
                scratch["warning_lastinfo"]=np.zeros_like(initial.warning.lastinfo)
                teacher.restore(state)
                self.teachers[k]=teacher;self.armids.add(k)

    def features(self):
        x=torch.cat((self.hist[:,-1],self.hist.mean(1),self.past[:,-1],self.past.mean(1)),1)
        group=self.which//8;variant=self.which%8;sign=1.-2.*(variant%2)
        t=self.tick*.02;yaw=self.pose()[2]
        vx=torch.where((group==1)&(t>=2)&(t<12),sign*(.45+.1*(variant//2))*self.cfg["straight_speed_m_s"],0.)
        angles=torch.tensor([5,10,16,24],device="cuda")[variant//2]*np.pi/180.
        goal=self.startyaw+torch.where(t<12,sign*angles,0.);d=goal-yaw
        wz=torch.where((group==2)&(t>=2)&(t<22),(1.5*torch.atan2(d.sin(),d.cos())).clamp(-self.cfg["yaw_rate_rad_s"],self.cfg["yaw_rate_rad_s"]),0.)
        return x,torch.stack((vx,wz),1)

    def solver(self):
        t=self.t
        wp.launch(servo_control,dim=(self.n,23),inputs=self.kernel_args,device="cuda")
        mw.step(self.g,self.d);self.metrics.zero_()
        mw.contact_force(self.g,self.d,self.contact_ids,False,self.forces)
        wp.launch(contact_loads,dim=self.d.naconmax,inputs=[self.d.nacon,self.d.contact.worldid,self.d.contact.geom,
                  self.table,self.forces,self.metrics,float(self.meter.contact_threshold_n)],device="cuda")

    def step(self,low,cmd):
        group=self.which//8
        a=torch.cat((low,self.arm),1).clamp(-1,1);self.target.copy_((self.offset+self.scale*a)*self.factor)
        pos=self.t["qpos"][:,:2].clone();yaw=self.pose()[2]
        at=self.tick>=torch.where(group==2,1100,torch.where(group==1,600,0))
        new=at&~self.stopping;self.stop[new]=torch.cat((pos,yaw[:,None]),1)[new];self.stopping|=new
        if self.graph is None:
            with wp.ScopedCapture(force_module_load=False) as cap:self.solver()
            self.graph=cap.graph
        live=torch.ones(self.n,device="cuda",dtype=torch.bool)
        count=torch.zeros_like(self.tick);support=torch.zeros(self.n,4,device="cuda",dtype=torch.bool)
        previous=self.prev.clone();measured=torch.zeros(self.n,8,device="cuda")
        p_final=torch.zeros(self.n,52,device="cuda");fails=torch.zeros_like(self.tick)
        for sub in range(10):
            wp.capture_launch(self.graph)
            loads=self.load[:,:4];ok=loads>=self.meter.wheel_threshold_n
            self.unload=torch.where(live,torch.where(ok.all(1),0,self.unload+1),self.unload)
            self.age=torch.where(live[:,None],torch.where(self.t["actuator_force"].abs()>=self.effort,self.age+1,0),self.age)
            roll,pitch,yaw,_,v,w=self.pose();q=self.t["qpos"]
            overflow=self.t["overflow"].long()&self.warnmask
            if bool((overflow!=0).any()) or bool((self.t["nefc"]>self.d.njmax).any()):
                raise OverflowError("Warp contact/constraint capacity exceeded")
            reason=torch.where(self.load[:,4]>self.meter.contact_threshold_n,1,
                torch.where(self.unload*.002>=self.cfg["unloaded_limit_s"],2,
                torch.where(torch.maximum(roll.abs(),pitch.abs())>=np.deg2rad(self.cfg["tilt_limit_deg"]),3,
                torch.where((self.age*.002>=self.cfg["sat_limit_s"]).any(1),4,
                torch.where(((q[:,self.armq]<self.bounds[:,0])|(q[:,self.armq]>self.bounds[:,1])).any(1),5,
                torch.where(~q.isfinite().all(1),6,0))))))
            count+=live.long();support[live]=ok[live];fails[live]=reason[live]
            measured[live]=torch.stack((v,w,roll,pitch,yaw,q[:,0],q[:,1],(self.age>0).float().mean(1)),1)[live]
            p_final[live]=self.proprio()[live]
            arm_live=()
            if self.armids:
                live_cpu=live.cpu().numpy();reason_cpu=reason.cpu().numpy()
                arm_live=[k for k in self.armids if live_cpu[k]]
                if arm_live and self.teacher_readback:self.teacher_readback.capture()
            for k in arm_live:
                if self.teacher_readback:self.teacher_readback.fill(self.cpu,k)
                else:mw.get_data_into(self.cpu,self.m,self.d,k)
                teacher=self.teachers[k]
                contact=self.meter.measure(self.cpu,wheel_slip=teacher.needs_wheel_slip)
                teacher.after(self.cpu,contact)
                if reason_cpu[k]==0:
                    label=teacher.before(self.cpu)
                    if sub==9 and label:self.arm[k]=tv(label.target[16:],torch.float32)
            live&=reason==0
        self.hist=torch.cat((self.hist[:,1:],p_final[:,None]),1);self.past=torch.cat((self.past[:,1:],a[:,None]),1)
        self.prev=a;self.tick+=1
        drift=torch.linalg.vector_norm(measured[:,5:7]-self.stop[:,:2],dim=1)*self.stopping
        diff=measured[:,4]-self.stop[:,2];headed=torch.atan2(diff.sin(),diff.cos()).abs()*self.stopping
        error=((measured[:,:2]-cmd)/torch.tensor([.07,.10],device="cuda")).square().sum(1)
        rate=1.-.35*error.clamp_max(10)-.4*(1-support.float().mean(1))-.20*(drift/.04+headed/.1).clamp_max(5)-.10*measured[:,2:4].abs().sum(1)/.15-.05*measured[:,7]-.05*(a[:,:16]-previous[:,:16]).abs().mean(1)
        terminal=fails!=0;trunc=(self.tick>=1500)&~terminal
        return rate*count/10.-2.*terminal.float(),count,terminal,trunc
