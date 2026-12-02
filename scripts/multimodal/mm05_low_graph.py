"""Fixed-width, live-weight L16 inference. Accept the graph only on bit-equal real inputs."""
import os
import numpy as np
import torch
from torch.distributions import Normal
from scripts.multimodal.mm05_common import ROOT,write


class FixedLow:
    def __init__(self,model):
        self.model=model
        self.x=torch.zeros(16,150,device="cuda");self.c=torch.zeros(16,2,device="cuda");self.n=torch.zeros(16,16,device="cuda")
        self.graph=None;self.usable=True;self.checked=False

    def compute(self):
        base,mu,v=self.model.parts(self.x,self.c)
        latent=mu+self.n*self.model.log_std.exp()
        act=(base+self.model.bound*latent.tanh()).clamp(-1,1)
        logp=Normal(mu,self.model.log_std.exp(),validate_args=False).log_prob(latent).sum(1)
        return torch.cat((act,latent,logp[:,None],v[:,None]),1)

    @torch.no_grad()
    def __call__(self,jobs,noise):
        x=np.zeros((16,150),np.float32);c=np.zeros((16,2),np.float32)
        for k,(xx,cc) in jobs.items():x[k]=xx;c[k]=cc
        self.x.copy_(torch.from_numpy(x));self.c.copy_(torch.from_numpy(c));self.n.copy_(torch.from_numpy(noise))
        if not self.checked:
            eager=self.compute().clone()
            stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(2):self.compute()
            torch.cuda.current_stream().wait_stream(stream)
            self.graph=torch.cuda.CUDAGraph()
            try:
                with torch.cuda.graph(self.graph,stream=stream):self.output=self.compute()
                self.graph.replay();self.usable=torch.equal(self.output,eager)
            except RuntimeError:
                self.usable=False
            self.checked=True
            write(ROOT/f"F/L16-fixed16/{os.getpid()}.json",dict(exact=self.usable,width=16,active=len(jobs),
                purpose="native low behavior including actual action, latent, log probability and value",additional_physics=0))
        if self.usable:
            self.graph.replay()
            return self.output.cpu().numpy()
        return self.compute().cpu().numpy()
