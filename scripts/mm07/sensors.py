"""Simulated sensor ABI. Robot pose is used by the ray caster and renderer only."""
from functools import lru_cache
import math
import numpy as np
import mujoco as mj
import torch
from torch import nn
from scripts.mm07.common import OLD,ROOT,TASKS,read,write,digest
from scripts.multimodal.obs_native import prepare_plant,appearance
from scripts.multimodal.obs_estimator import Estimator,load_encoder,language
from scripts.multimodal.obs_look import WristSensors
from p6_base import BaseDrive

SENSOR_ABI=dict(version="mm07-assumed-onboard-v1",hardware_verified=False,wrist="original native wrist_rgbd, 128x128 (legacy diagnostic 256), 10Hz",
    front="simulated 128x128 RGB, body translation [+0.20,0,+0.12] m, forward +X, up +Z, vertical FoV 65 deg",
    lidar="32 planar first returns over +/-75 degrees, same body-mounted origin, 0.05..5 m; robot geoms masked",
    clock="synchronous 10 Hz ideal exposures, causal hold; zero injection delay and distortion",odometry="train-calibrated wheel encoder projection and gravity-projected gyro, zero origin, no root pose input")

class ExtraSensors:
    def __init__(self,side,size=128):
        self.m=prepare_plant(ROOT,side,15);self.d=mj.MjData(self.m);self.size=size
        self.base=self.m.body("m1_base_link").id;self.orig=self.m.light_diffuse.copy()
        self.robot=self.m.body_rootid[self.m.geom_bodyid]==self.base
        self.groups=self.m.geom_group.copy();self.option=mj.MjvOption();self.option.sitegroup[:]=0;self.option.geomgroup[3:]=0
        self.renderer=mj.Renderer(self.m,size,size)
    def reset(self,j):
        self.m.light_diffuse[:]=self.orig;appearance(self.m,j)
    def capture(self,q,v):
        m,d=self.m,self.d;d.qpos[:]=q;d.qvel[:]=v;mj.mj_forward(m,d)
        R=d.xmat[self.base].reshape(3,3);origin=d.xpos[self.base]+R@np.array([.20,0,.12])
        self.renderer.update_scene(d,camera="p6_overview",scene_option=self.option)
        for cam in self.renderer.scene.camera:
            cam.pos[:]=origin;cam.forward[:]=R[:,0];cam.up[:]=R[:,2]
            half=float(cam.frustum_near)*np.tan(np.deg2rad(65/2));cam.frustum_top=half;cam.frustum_bottom=-half
        front=self.renderer.render().copy()
        gid=np.array([-1],np.int32);mask=np.array([1,1,1,0,0,0],np.uint8)
        m.geom_group[self.robot]=5;ranges=[]
        try:
            for angle in np.linspace(-75,75,32)*np.pi/180:
                direction=R@np.array([np.cos(angle),np.sin(angle),0.])
                hit=mj.mj_ray(m,d,origin,direction,mask,1,-1,gid)
                ranges.append(hit if .05<=hit<=5 else 5.)
        finally:m.geom_group[:]=self.groups
        return front,np.asarray(ranges,"f")

def odometry(p,t,coefs,prev=None):
    vel=np.asarray(p)[35:39]@coefs
    rate=float(np.dot(p[-3:],-p[-6:-3]))
    stamp,x,y,ang=prev or (t,0.,0.,0.)
    dt=max(0.,t-stamp);mid=ang+.5*dt*rate
    x+=dt*vel*np.cos(mid);y+=dt*vel*np.sin(mid);ang+=dt*rate
    return (float(t),x,y,ang),np.array([x,y,np.sin(ang),np.cos(ang),vel,rate],"f")

class Vision(Estimator):
    def __init__(self,variant,size=128):
        super().__init__(size);self.variant=variant
        if variant!="E0":
            from torchvision.models import resnet18
            def residual(ch):
                m=resnet18(weights=None,norm_layer=lambda n:nn.GroupNorm(min(8,n),n))
                m.conv1=nn.Conv2d(ch,64,7,2,3,bias=False);m.fc=nn.Linear(512,64);return m
            self.stem=residual(7)
            if variant in ("E2","E3"):self.front=residual(3)
            width=64+83+64*int(variant in ("E2","E3"))+38*int(variant=="E3")
            self.join=nn.Sequential(nn.Linear(width,128),nn.LayerNorm(128),nn.SiLU())
    def features(self,rgb,depth,valid,front=None,extra=None):
        v=self.encode_image(rgb,depth,valid)
        if self.variant in ("E2","E3"):v=torch.cat((v,self.front(front.permute(0,3,1,2).float()/255.-.5)),1)
        if self.variant=="E3":v=torch.cat((v,extra),1)
        return v
def load_vision(path,device="cpu"):
    pkg=torch.load(path,map_location="cpu",weights_only=False)
    if pkg.get("abi")!="mm07-sensors-v1":raise ValueError("Foreign sensor package")
    m=Vision(pkg["variant"],pkg["size"]);m.load_state_dict(pkg["model"]);return m.to(device).eval(),pkg

class Navigation:
    def __init__(self,world,spec):
        self.world=world;self.spec=spec;self.task=language(world.job);self.hidden=None;self.pred=None
        target=spec.get("vision") or read(OLD/"A/estimator-selection.json")["selected"]["weights"]
        self.sha=digest(target);self.extra=None;self.frames=[];self.ranges=[];self.rows=[];self.state=None;self.stamp=None
        if spec.get("vision"):
            self.model,p=load_vision(target);self.variant=p["variant"];self.coefs=np.array(p["odometry"])
            if self.variant in ("E2","E3"):self.extra=ExtraSensors(world.job["side"]);self.extra.reset(world.job)
        else:self.model=load_encoder(target,"cpu");self.variant="legacy";self.coefs=np.zeros(4)
        self.drive=BaseDrive(world.m,world.d,world.cfg)
        self.age=0.;self.stable=0;self.armed=False;self.cursor=0;self.last_time=None;self.feature25=None
        if spec["controller"]=="engineering-sensors":
            ep=OLD/f"B/full/{int(np.argmax(self.task)):04}"/"episode"
            ph=np.load(ep/"judge_phase.npy");self.ref=np.load(ep/"high9_applied.npy");self.switch=int(np.flatnonzero(ph>=2)[0])
            self.start_time=None
    @torch.no_grad()
    def estimate(self,o):
        t=float(o["time"])
        self.state,odom=odometry(o["p"],t,self.coefs,self.state)
        if o["image"] is not None and self.stamp!=o["image_t"]:
            image=[torch.as_tensor(np.ascontiguousarray(a))[None] for a in o["image"]]
            front=vec=None
            if self.extra:
                im,lidar=self.extra.capture(self.world.d.qpos,self.world.d.qvel)
                self.frames.append(im);self.ranges.append(lidar);front=torch.from_numpy(im)[None]
                vec=torch.from_numpy(np.r_[lidar/5,odom].astype("f"))[None]
            vis=self.model.encode_image(*image) if self.variant=="legacy" else self.model.features(*image,front,vec)
            legal=torch.from_numpy(np.r_[o["p"],o["prev"],o["executor"],self.task].astype("f"))
            out,_,self.hidden=self.model.sequence(vis[:,None],legal[None,None],self.hidden)
            self.pred=out[0,0].numpy();self.feature25=np.r_[self.pred,self.hidden[0,0,:15].numpy()].astype("f");self.stamp=o["image_t"]
        return self.pred.copy()
    def action(self,o):
        est=self.estimate(o);mode=self.spec.get("navigation");estimated=est[:4].copy()
        if mode in ("xy","xy+yaw"):est[:2]=o["oracle"][:2]
        if mode in ("yaw","xy+yaw"):est[2:4]=o["oracle"][2:4]
        yaw=float(np.arctan2(est[2],est[3]));t=o["time"]
        if self.spec["controller"]=="engineering-sensors":
            # Four offline reference templates, selected solely by the instruction. Transitions use sensor estimates.
            self.stable=self.stable+1 if np.linalg.norm(est[:2])<.010 and abs(yaw)<np.deg2rad(1) and abs(self.state[3]-(self.previous_yaw if hasattr(self,'previous_yaw') else self.state[3]))<.002 else 0
            self.previous_yaw=self.state[3]
            if self.stable>=50 and not self.armed:self.armed=True;self.cursor=self.switch
            if not self.armed:self.cursor=min(self.switch-1,self.cursor+1)
            else:self.cursor=min(len(self.ref)-1,self.cursor+1)
            cmd=self.ref[self.cursor].copy();navmode="hold" if self.armed else "approach"
            if self.armed and np.any(abs(cmd[:2])>.002):
                self.rows.append([t,*estimated,*cmd[:2],self.cursor]);return cmd
        else:
            cmd=o["expert"].copy()
            navmode="approach" if self.world.teacher.phase=="approach_base" else "hold"
        state=dict(xy=np.zeros(2),yaw=0.,yaw_rate=float(np.dot(o["p"][-3:],-o["p"][-6:-3])))
        self.drive.wheel_commands(self.world.d,est[:2],yaw,navmode,state=state,emit=False)
        cmd[:2]=[self.drive.last_speed,self.drive.effective_yaw_request]
        if t<2.:cmd[:2]=0.
        self.rows.append([t,*estimated,*cmd[:2],int(self.drive.arrived) if hasattr(self.drive,"arrived") else -1])
        return cmd
    def finish(self):
        dest=ROOT/"runs"/self.spec["id"]
        np.save(dest/"navigation.npy",np.asarray(self.rows))
        if self.frames:np.savez(dest/"sensor-stream.npz",front=self.frames,lidar=self.ranges)
        if self.extra:self.extra.renderer.close()
        return dict(variant=self.variant,sha256=self.sha,mode=self.spec.get("navigation"),simulated_sensor_ABI=SENSOR_ABI,
              privilege="onboard high-level + analytic low" if self.spec["controller"]=="engineering-sensors" else "estimated nav + privileged P6 arm/stages")
