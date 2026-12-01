"""Fixed-shape FP32 backward graphs. Sampling, targets and Adam state live outside capture."""
import os
import torch


class BackwardGraph:
    def __init__(self, params, values, objective):
        self.params=tuple(params)
        self.buffers=tuple(torch.empty_like(x) for x in values)
        self.graph=torch.cuda.CUDAGraph()
        for buf,x in zip(self.buffers,values,strict=True):
            buf.copy_(x)
        for p in self.params:
            p.grad=None
        with torch.cuda.graph(self.graph):
            self.loss=objective(*self.buffers)
            self.loss.backward()
            self.norm=torch.nn.utils.clip_grad_norm_(self.params,10.)
        self.gradients=tuple(p.grad for p in self.params)

    def replay(self, values):
        for buf,x in zip(self.buffers,values,strict=True):
            buf.copy_(x)
        # BC and TD3 alternate on the same parameters and own independent gradient buffers.
        for p,g in zip(self.params,self.gradients,strict=True):
            if p.grad is not g:
                p.grad=g
        self.graph.replay()


class FixedBackward:
    def __init__(self):
        self.enabled=os.getenv("MM04_EAGER_OPTIMIZER")!="1"
        self.graphs={}
        self.counts={}
        self.unavailable={}

    def run(self,name,params,values,objective):
        counts=self.counts.setdefault(name,dict(eager=0,graph=0))
        use_cuda=self.enabled and values[0].is_cuda and all(x.shape[0]==256 for x in values)
        if not use_cuda or name in self.unavailable or counts["eager"]==0:
            counts["eager"]+=1
            return False
        if name not in self.graphs:
            try:
                self.graphs[name]=BackwardGraph(params,values,objective)
            except RuntimeError as exc:
                if "captur" not in str(exc).lower() and not isinstance(exc,torch.OutOfMemoryError):
                    raise
                self.unavailable[name]=str(exc)
                counts["eager"]+=1
                return False
        g=self.graphs[name]
        if any(x.shape!=y.shape or x.dtype!=y.dtype for x,y in zip(values,g.buffers,strict=True)):
            counts["eager"]+=1
            return False
        g.replay(values)
        counts["graph"]+=1
        return True

    def receipt(self):
        return dict(process_counts=self.counts,eager_fallback=self.unavailable)
