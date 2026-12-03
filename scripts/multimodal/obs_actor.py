"""Explicit feature contracts for supervised high-level policies paired with the analytic low controller."""
from pathlib import Path
import numpy as np
import torch
from torch import nn
from scripts.multimodal.mm05_common import read,digest,signature

ABI="MM06-OBS-recurrent-high9-v1"
METHOD_NAMES={"O-ANA":"特权几何与阶段的学习高层＋解析低层","V-ANA":"视觉学习高层＋解析低层、无教师接管"}
ORACLE_DIM=25
LANG=4
BASE=52+23+4+LANG+2
def schema():
    return dict(version=ABI,physical_low="OBS-P6-shadow-local-vxwz-2ms-20ms-v1",
        common=["52 allowed proprioception values (joint positions/velocities, gravity and angular velocity)",
                "previous 23 actually applied normalized commands","previous actual vx,wz plus low PI integral and stance yaw",
                "4-way encoding of the pull/push, 15/25 degree instruction","actual exposure age and previous elapsed control dt"],
        oracle25=["station error body x","station error body y","sin heading error","cos heading error",
            "parking error body x","parking error body y","handle body x","handle body y","handle body z",
            "hinge rad","hinge rad/s","handle in TCP x","handle in TCP y","handle in TCP z",
            "body forward speed","planar speed","judge progress / 12","shadow P6 progress / 13",
            "judge ready duration","shadow P6 good duration","shadow locked reference error body x",
            "shadow locked reference error body y","sin shadow locked heading error","cos shadow locked heading error","goal / 25"],
        visual="real wrist RGB-D at selected native resolution, frozen learned spatial features at each real exposure; no oracle columns",
        excluded=["teacher arm target", "Arm.command", "expert9", "next reference", "episode clock", "absolute frame number"],
        high9=["body vx m/s","body wz rad/s","absolute arm1..arm6 normalized","absolute jaw normalized"],
        recurrent="causal GRU128, only reset at original frame0, actual histories restored or re-encoded for suffixes",
        action_limits=[.07,.08,1,1,1,1,1,1,1])

def language(side,goal):
    if side not in ("push","pull") or goal not in (15,25):raise ValueError("Unknown language task")
    x=np.zeros(4,"f");x[(side=="push")*2+(goal==25)]=1
    return x
def sensor(method,root,seed=None,round_id=None):
    if method=="O-ANA":return dict(kind="declared_privileged_relative_geometry",width=25)
    state=read(Path(root)/"A/estimator-selection.json")
    admission=read(Path(root)/"F/visual-admission.json")
    s=state["selected"]
    full=bool(state.get("gate_passed") and admission.get("admitted"))
    limited=bool(admission.get("admit_pilot") and seed==admission.get("seed")==1701
                 and round_id is not None and 0<=round_id<=min(1,admission.get("max_dagger_round",-1))
                 and state.get("navigation_evidence",{}).get("supports_limited_pilot"))
    if not (full or limited) or admission.get("estimator_sha256")!=s["sha256"]:
        raise ValueError("Unadmitted visual seed/round or mismatched geometry-and-navigation evidence")
    if digest(s["weights"])!=s["sha256"]:raise ValueError("Wrong frozen visual encoder")
    return dict(kind="frozen_RGBD_spatial_encoder",width=int(s["feature_dim"]),path=str(s["weights"]),sha=s["sha256"],resolution=s["resolution"])
def encoder(spec,device):
    if spec["kind"]!="frozen_RGBD_spatial_encoder":return None
    from scripts.multimodal.obs_estimator import load_encoder
    if digest(spec["path"])!=spec["sha"]:raise ValueError("Visual encoder changed")
    return load_encoder(spec["path"],device).requires_grad_(False).eval()
def imaging(net,rgb,depth,valid,device):
    with torch.no_grad():
        return net.encode_image(*(torch.as_tensor(np.ascontiguousarray(x),device=device) for x in (rgb,depth,valid)))
def legal(p,prev,executor,task,age,dt):
    return np.concatenate((p,prev,executor,task,np.stack((age/.1,dt/.02),axis=-1)),axis=-1).astype("f")
class Policy(nn.Module):
    def __init__(self,spec,mean,std,label_scale):
        super().__init__()
        width=BASE+spec["width"]
        self.register_buffer("mean",torch.as_tensor(mean,dtype=torch.float32).reshape(width))
        self.register_buffer("std",torch.as_tensor(std,dtype=torch.float32).reshape(width))
        self.register_buffer("scale",torch.as_tensor(label_scale,dtype=torch.float32).reshape(9))
        self.input=nn.Sequential(nn.Linear(width,160),nn.LayerNorm(160),nn.SiLU(),nn.Linear(160,128),nn.SiLU())
        self.memory=nn.GRU(128,128,batch_first=True)
        self.head=nn.Sequential(nn.Linear(128,128),nn.SiLU(),nn.Linear(128,9))
        self.geometry=nn.Linear(128,ORACLE_DIM)
        self.stage=nn.Linear(128,12)
    def recurrent(self,x,h=None):
        z=self.input(((x-self.mean)/self.std).clamp(-12,12))
        return self.memory(z,h)
    def actions(self,h):
        return self.head(h).tanh()*self.scale
def export_info(checkpoint):
    return {k:checkpoint[k] for k in ("abi","method","seed","round","spec","mean","std","label_scale","model","normalization","dataset_sha","updates")}
class Online:
    def __init__(self,path,device="cuda"):
        p=torch.load(path,map_location="cpu",weights_only=False)
        if p["abi"]!=ABI:raise ValueError("Foreign supervised actor")
        self.meta=p;self.method=p["method"];self.spec=p["spec"];self.device=device
        self.model=Policy(self.spec,p["mean"],p["std"],p["label_scale"]).to(device).eval()
        self.model.load_state_dict(p["model"])
        self.visual=encoder(self.spec,device)
        self.reset()
    def reset(self):self.states={}
    def begin(self,k,job):
        self.states[k]=dict(last_t=None,hidden=torch.zeros(1,1,128,device=self.device),
            frame=np.zeros(self.spec["width"],"f"),frame_stamp=None,task=language(job["side"],int(job["goal"])))
    @torch.no_grad()
    def act(self,observations):
        cameras=[k for k,o in observations.items() if self.method=="V-ANA" and o.get("image") is not None]
        if cameras:
            fields=[np.stack([observations[k]["image"][j] for k in cameras]) for j in range(3)]
            if fields[0].shape[1:3]!=(self.spec["resolution"],)*2:raise ValueError("Native RGB-D resolution mismatch")
            feats=imaging(self.visual,*fields,self.device).cpu().numpy()
            for k,v in zip(cameras,feats):self.states[k]["frame"]=v.copy();self.states[k]["frame_stamp"]=observations[k]["image_t"]
        keys=list(observations);x=[];h=[]
        for k in keys:
            s=self.states[k];o=observations[k];t=float(o["time"]);age=t-float(o["image_t"])
            dt=.02 if s["last_t"] is None else t-s["last_t"]
            if not -1e-7<=age<=.10001 or not 0<dt<.02001:raise ValueError((age,dt))
            s["last_t"]=t
            if self.method=="O-ANA":extra=o["oracle"]
            else:
                if s["frame_stamp"]!=o["image_t"]:raise ValueError("Missing causal RGB-D exposure")
                extra=s["frame"]
            x.append(np.r_[legal(o["p"],o["prev"],o["executor"],s["task"],np.array(age),np.array(dt)),extra])
            h.append(s["hidden"])
        inp=torch.as_tensor(np.stack(x),device=self.device,dtype=torch.float32)[:,None]
        y,new=self.model.recurrent(inp,torch.cat(h,dim=1));acts=self.model.actions(y[:,0]).cpu().numpy()
        for i,k in enumerate(keys):self.states[k]["hidden"]=new[:,i:i+1].clone()
        return dict(zip(keys,acts))
    def capture(self):
        return {k:v|dict(hidden=v["hidden"].detach().cpu().clone()) for k,v in self.states.items()}
    def restore(self,p):
        self.states={int(k):v|dict(hidden=v["hidden"].to(self.device)) for k,v in p.items()}

