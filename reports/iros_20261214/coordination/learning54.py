"""I02. Equal-size causal history estimators. CPU only. Truth is target-only."""
from pathlib import Path
import numpy as np
import torch
from torch import nn

class Estimator(nn.Module):
    def __init__(self,kind,d=32):
        super().__init__()
        assert kind in ('plain','structured')
        self.kind=kind
        self.embed=nn.Linear(6,d)
        self.parts=nn.Parameter(.03*torch.randn(8,d))
        self.clock=nn.Parameter(.03*torch.randn(12,d))
        self.query=nn.Linear(d,d)
        self.key=nn.Linear(d,d)
        self.value=nn.Linear(d,d)
        self.cell=nn.TransformerEncoderLayer(d,4,dim_feedforward=64,batch_first=True,
            activation='gelu',dropout=0.,norm_first=True)
        self.pred=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,6))
        # Graph distance to the arm and hand. Bias uses only robot/proxy measurements.
        self.register_buffer("path",torch.tensor([-.65]*4+[-.25,0.,0.,0.]))

    def forward(self,x,raw):
        # x is [B, 12, 8, 6]. Only history ending on the current observed step.
        f=self.embed(x)+self.parts
        score=(self.query(f[:,:,6:7])*self.key(f)).sum(-1)/(f.size(-1)**.5)
        if self.kind=="structured":
            power=(raw[:,:,6,3:]*raw[:,:,7,:3]).sum(-1)
            # Velocity and force are world coordinates at the gripper.
            score=score+self.path+torch.tanh(power.unsqueeze(-1)/.06)*self.path
        a=(self.value(f)*score.softmax(-1).unsqueeze(-1)).sum(-2)
        # Predict only the final token, no future token or teacher forcing.
        h=self.cell(a+f[:,:,6]+self.clock)
        return self.pred(h[:,-1])

def restore(root,kind,seed=3):
    p=Path(root)/'weights'/f'{kind}-{seed}.pt'
    checkpoint=torch.load(p,weights_only=True,map_location='cpu')
    model=Estimator(kind)
    model.load_state_dict(checkpoint['state'])
    model.eval()
    @torch.inference_mode()
    def read(history):
        a=torch.from_numpy(np.array(history,dtype='f')).unsqueeze(0)
        assert a.shape==(1,12,8,6)
        out=model(((a-checkpoint['mean'])/checkpoint['std']).clamp(-8,8),a)[0].numpy()
        return history[-1,6,3:]+np.clip(out[:3],-1.,1.),out[3:]
    return read

