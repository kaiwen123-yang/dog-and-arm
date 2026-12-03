"""Optional bitwise-verified CUDA graphs for the H06 padded16 behaviour contract."""
import numpy as np
import torch
from learning.multimodal.mm03_low import LowPolicy
from scripts.multimodal.mm05_task_graph import Graph
from scripts.multimodal.mm06_policy import Group06,INPUT_DIM,STATE_DIM,SCALES,backbone_input,bounds,project

class Fixed06:
    def __init__(self,g):
        self.g=g;self.camera=None;self.cmd_graph=None
        self.xhost=torch.empty((16,520+230+3+18),dtype=torch.float32,pin_memory=True)
        self.xgpu=torch.zeros_like(self.xhost,device=g.device)
        self.mag=torch.tensor(SCALES,device=g.device)
        self.keys=("state","proposal","act","action","low_features150","geometry","causal")
        self.split=np.cumsum([STATE_DIM,9,9,23,150,30,INPUT_DIM])[:-1]
        self.graph=Graph(self.forward)
        self.actor=g.actor
    def forward(self):
        g=self.g;x=self.xgpu
        h=x[:,:520].contiguous().reshape(16,10,52);p=x[:,520:750].contiguous().reshape(16,10,23)
        sensor=x[:,750:753].contiguous();e=x[:,753:].contiguous()
        causal=backbone_input(g.enc,g.visual,g.text,h,p,sensor,e)
        y,nh=g.memory(causal[:,None],g.hidden)
        state=torch.cat((y[:,0],e),-1)
        z=g.actor(state).clamp(-1,1);a=project(state,z);hi=a*self.mag
        physical=torch.cat((g.low(h,p,hi[:,:2]),hi[:,2:]),-1).clamp(-1,1)
        return torch.cat((state,z,a,physical,LowPolicy.features(h,p),g.memory.geometry(y[:,0]),causal),-1),nh
    def vision(self,obs,cams):
        if self.camera is None:
            ref=obs[cams[0]]["image"]
            self.host_image=[torch.zeros((16,*v.shape),dtype=torch.as_tensor(v).dtype,pin_memory=True) for v in ref]
            self.gpu_image=[torch.zeros_like(x,device=self.g.device) for x in self.host_image]
            self.camera=Graph(lambda:self.g.enc.encode_visual(*self.gpu_image))
        for i,(cpu,gpu) in enumerate(zip(self.host_image,self.gpu_image)):
            values=cpu.numpy();values.fill(0)
            for k in cams:values[k]=obs[k]["image"][i]
            gpu.copy_(cpu,non_blocking=True)
        enc=self.camera.replay()
        self.g.visual[cams]=enc[cams]
    @torch.no_grad()
    def observe(self,obs):
        g=self.g;keys=list(obs)
        if not keys:return {}
        cams=[k for k in keys if obs[k]["image"] is not None]
        if cams:self.vision(obs,cams)
        first=g.fresh.copy();dt=np.full(16,.02);sensor=np.zeros((16,3),"f")
        for k in keys:
            o=obs[k];age=o["time"]-o["image_t"];delta=.02 if first[k] else o["time"]-g.last_t[k]
            if age< -1e-7 or not 0<delta<.02001:raise ValueError("Invalid H06 observation time")
            dt[k]=delta;sensor[k]=[age/.1,1.,delta/.02]
            if first[k]:g.hist[k]=o["p"];g.prev[k]=o["prev"]
            else:
                g.hist[k,:-1]=g.hist[k,1:];g.prev[k,:-1]=g.prev[k,1:]
                g.hist[k,-1]=o["p"];g.prev[k,-1]=o["prev"]
            g.last_t[k]=o["time"];g.fresh[k]=False
        e,conflict,relax=bounds(g.hist[:,-1],g.prev[:,-1],g.prev[:,-2],first,dt,g.limits)
        host=self.xhost.numpy();host[:,:520]=g.hist.reshape(16,-1);host[:,520:750]=g.prev.reshape(16,-1)
        host[:,750:753]=sensor;host[:,753:]=e
        self.xgpu.copy_(self.xhost,non_blocking=True)
        packed,nh=self.graph.replay();g.hidden[:,keys]=nh[:,keys]
        values=packed.cpu().numpy()
        out={}
        for k in keys:
            v=dict(zip(self.keys,np.split(values[k],self.split),strict=True))
            out[k]=v|dict(executor=v["state"][-18:],base=np.zeros(9,"f"),high_request_raw=v["proposal"]*SCALES,
                applied_high_si=v["act"]*SCALES,conflict=conflict[k],constraint_relaxation=relax[:,k])
        return out

    def command(self):
        x=self.cmd_gpu
        z=x[:,:9].contiguous().clamp(-1,1);state=x[:,9:9+STATE_DIM].contiguous()
        q=9+STATE_DIM
        hist=x[:,q:q+520].contiguous().reshape(16,10,52);prev=x[:,q+520:].contiguous().reshape(16,10,23)
        a=project(state,z);hi=a*self.mag
        phys=torch.cat((self.g.low(hist,prev,hi[:,:2]),hi[:,2:]),-1).clamp(-1,1)
        return torch.cat((z,a,phys),-1)
    @torch.no_grad()
    def action_for(self,features,proposals):
        if self.cmd_graph is None:
            self.cmd_host=torch.zeros((16,9+STATE_DIM+750),dtype=torch.float32,pin_memory=True)
            self.cmd_gpu=torch.zeros_like(self.cmd_host,device=self.g.device)
            self.cmd_graph=Graph(self.command)
        keys=list(features);h=self.cmd_host.numpy();q=9+STATE_DIM
        h[:,:q]=0
        for k in keys:h[k,:9]=proposals[k];h[k,9:q]=features[k]["state"]
        h[:,q:q+520]=self.g.hist.reshape(16,-1);h[:,q+520:]=self.g.prev.reshape(16,-1)
        self.cmd_gpu.copy_(self.cmd_host,non_blocking=True);values=self.cmd_graph.replay().cpu().numpy()
        return {k:features[k]|dict(proposal=values[k,:9],high_request_raw=values[k,:9]*SCALES,act=values[k,9:18],
            applied_high_si=values[k,9:18]*SCALES,action=values[k,18:]) for k in keys}

