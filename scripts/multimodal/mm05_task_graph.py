"""Fixed 16-row FP32 inference graphs. Inactive lanes keep their previous causal state."""
from contextlib import nullcontext
import numpy as np
import torch

from learning.multimodal.mm03_low import LowPolicy
from scripts.multimodal.mm04_c import encode_input


class Graph:
    def __init__(self,fn):
        # Only instantiate during a collection boundary with no capture in this process.
        stream=torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2): fn()
        torch.cuda.current_stream().wait_stream(stream)
        self.g=torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.g,stream=stream,capture_error_mode="thread_local"):
            self.out=fn()
    def replay(self):
        self.g.replay()
        return self.out


class FixedTask:
    def __init__(self,g):
        if g.belief or (g.adapter and g.adapter.kind=="oracle"):
            raise ValueError("This graph is for the registered observable H9 parent")
        self.group=g;self.actor=None;self.graph_actor=None;self.graph_feat=None;self.graph_image=None
        self.hs=torch.empty((16,10*52+10*23+3),dtype=torch.float32,pin_memory=True)
        self.gs=torch.empty_like(self.hs,device=g.device)
        self.h=self.gs[:,:520].view(16,10,52);self.p=self.gs[:,520:750].view(16,10,23);self.t=self.gs[:,750:]
        self.state=torch.zeros(16,g.dim,device=g.device);self.base=torch.zeros(16,9,device=g.device)
        self.noise=torch.zeros_like(self.base)
        self.mask=torch.zeros(16,dtype=torch.bool,device=g.device)
        self.rgb=torch.zeros(16,64,64,3,dtype=torch.uint8,device=g.device)
        self.depth=torch.zeros(16,64,64,device=g.device);self.valid=torch.zeros_like(self.depth,dtype=torch.bool)
        self.mask_host=np.zeros(16,bool)
        self.names=("state","base","low_features150","causal")+(("observed_base",) if g.observer is not None else ())
        self.cuts=np.cumsum((g.dim,9,150,157)+((9,) if g.observer is not None else ()))[:-1]

    def image(self):return self.group.enc.encode_visual(self.rgb,self.depth,self.valid)

    def features(self):
        g=self.group;enc=g.enc
        h,p,t=self.h,self.p,self.t
        causal=encode_input(enc,g.visual,g.text,h[:,-1],p[:,-1],t[:,:1],t[:,1:2])
        high,_=enc.high_features(g.visual,g.text,h,p,t)
        base=high/g.scale
        seq=torch.cat((((h-enc.proprio_mean)/enc.proprio_std).clamp(-10,10),
                       ((p-enc.action_mean)/enc.action_std).clamp(-10,10)),-1)
        state=torch.cat((g.visual,g.text,enc.history_model(seq.flatten(1)),seq[:,-1],base),-1)
        next_h=g.aug_hidden
        if g.adapter is not None:
            delta,next_h,_,_=g.adapter(causal[:,None],g.aug_hidden)
            base=base+delta[:,0]
        parts=(state,base,LowPolicy.features(h,p),causal)
        observer_h=g.observer_hidden
        if g.observer is not None:
            delta,observer_h,_,_=g.observer(causal[:,None],g.observer_hidden)
            parts+=(base+delta[:,0],)
        return torch.cat(parts,1),next_h,observer_h

    def actions(self):
        g=self.group
        raw=self.base+(self.actor(self.state)+self.noise).clamp(-.25,.25)
        a=raw.clamp(-1,1);hi=a*g.scale
        phys=torch.cat((g.low(self.h,self.p,hi[:,:2]),hi[:,2:]),1).clamp(-1,1)
        return torch.cat((raw*g.scale,a,phys),1)

    def histories(self):
        host=self.hs.numpy();g=self.group
        host[:,:520]=g.hist.reshape(16,520);host[:,520:750]=g.prev.reshape(16,230);host[:,750:]=g.timing
        self.gs.copy_(self.hs,non_blocking=True)

    @torch.no_grad()
    def observe(self,obs):
        if not obs:return {}
        g=self.group;keys=list(obs)
        cams=[k for k in keys if obs[k]["image"] is not None]
        if cams:
            if self.graph_image is None:self.graph_image=Graph(self.image)
            for i,buffer in enumerate((self.rgb,self.depth,self.valid)):
                ar=obs[cams[0]]["image"][i];values=np.zeros((16,*ar.shape),ar.dtype)
                for k in cams:values[k]=obs[k]["image"][i]
                buffer.copy_(torch.from_numpy(values))
            vis=self.graph_image.replay()
            g.visual[cams]=vis[cams]
        for k,o in obs.items():
            if o["image_t"]>o["time"]+1e-7:raise ValueError("Future camera frame")
            if g.fresh[k]:
                g.hist[k]=o["p"];g.prev[k]=o["prev"];g.fresh[k]=False
            else:
                g.hist[k,:-1]=g.hist[k,1:];g.prev[k,:-1]=g.prev[k,1:]
                g.hist[k,-1]=o["p"];g.prev[k,-1]=o["prev"]
            g.timing[k]=(o["time"]-o["image_t"],1.,o["time"])
        self.histories()
        if self.graph_feat is None:self.graph_feat=Graph(self.features)
        full,hidden,observer_h=self.graph_feat.replay()
        if g.observer is not None:g.observer_hidden[:,keys]=observer_h[:,keys]
        if g.adapter is not None:g.aug_hidden[:,keys]=hidden[:,keys]
        packed=full.cpu().numpy()
        return {k:dict(zip(self.names,np.split(packed[k],self.cuts),strict=True)) for k in keys}

    @torch.no_grad()
    def act(self,features,keys,rng,explore,actor):
        if actor is not self.actor:
            self.actor=actor;self.graph_actor=Graph(self.actions)
        g=self.group
        s=np.zeros((16,g.dim),np.float32);b=np.zeros((16,9),np.float32);n=np.zeros((16,9),np.float32)
        for k in keys:
            s[k]=features[k]["state"];b[k]=features[k]["base"]
            if explore:n[k]=rng.normal(0,.035,size=9)
        self.state.copy_(torch.from_numpy(s));self.base.copy_(torch.from_numpy(b));self.noise.copy_(torch.from_numpy(n))
        self.histories()
        packed=self.graph_actor.replay().cpu().numpy()
        return {k:features[k]|dict(high_request_raw=packed[k,:9],act=packed[k,9:18],action=packed[k,18:]) for k in keys}
