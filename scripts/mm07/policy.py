"""Common feedback-rate GRU. Outputs are always decoded at the current 20 ms boundary."""
import numpy as np
import torch
from torch import nn
from scripts.multimodal.obs_actor import Policy,language,legal
from scripts.mm07.common import ABI,FAMILY_SCALE

class Actor(Policy):
    def __init__(self,family,norm,offset,scale,width=25):
        spec={"width":width}
        super().__init__(spec,norm["mean"],norm["std"],FAMILY_SCALE)
        self.family=family
        self.horizon=8 if family=="C" else 1
        if self.horizon>1:
            self.head[-1]=nn.Linear(128,self.horizon*9)
        self.register_buffer("arm_off",torch.tensor(offset,dtype=torch.float32))
        self.register_buffer("arm_scale",torch.tensor(scale,dtype=torch.float32))
    def decode(self,h,x):
        z=self.head(h).reshape(*h.shape[:-1],self.horizon,9).tanh()*self.scale
        if self.family=="B":
            q=((x[...,16:22]-self.arm_off)/self.arm_scale).unsqueeze(-2)
            return torch.cat((z[...,:2],(q+2.*z[...,2:8]).clamp(-1,1),z[...,8:]),-1)
        return z

def feature(o,task,last=None,extra=None):
    t=float(o["time"]);dt=.02 if last is None else t-last
    age=t-float(o["image_t"])
    v=legal(o["p"],o["prev"],o["executor"],task,np.array(age),np.array(dt))
    if age< -1.e-7 or age>.10001 or dt<=0 or dt>.02001:raise ValueError((age,dt))
    return np.r_[v,o["oracle"] if extra is None else extra].astype("f")

def load_actor(path,device="cpu"):
    p=torch.load(path,map_location="cpu",weights_only=False)
    if p["abi"]!=ABI:raise ValueError(f"Foreign policy {path}")
    net=Actor(p["family"],p["norm"],p["arm_offset"],p["arm_scale"],p.get("width",25))
    net.load_state_dict(p["model"]);return net.to(device).eval(),p
