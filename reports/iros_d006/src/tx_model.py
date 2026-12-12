"""Causal residual Transformer with chronological tokens. D006 inference and reusable D005 observers."""
from functools import lru_cache
import os
from pathlib import Path
import math

import numpy as np
import torch
from torch import nn

from sense import Sense as FrozenSense, _features
from force_data import sha, read
from force_run import SEEDS, UPDATES, digest

HOME = Path(os.environ["G"])
HISTORY = {"tx9":9, "tx5":5}
WIDTH = 32
HEADS = 4
DEPTH = 2


class Block(nn.Module):
    def __init__(self, h):
        super().__init__()
        self.pre = nn.LayerNorm(WIDTH)
        self.qkv = nn.Linear(WIDTH, 3*WIDTH)
        self.project = nn.Linear(WIDTH, WIDTH)
        self.ff = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, WIDTH*2),
                                nn.GELU(), nn.Linear(WIDTH*2, WIDTH))
        self.register_buffer("future",torch.ones(h,h,dtype=torch.bool).triu(diagonal=1))

    def forward(self, x):
        n,h,_ = x.shape
        q,k,v = self.qkv(self.pre(x)).view(n,h,3,HEADS,WIDTH//HEADS).permute(2,0,3,1,4).unbind()
        logits = (q @ k.transpose(-1,-2)) / math.sqrt(WIDTH//HEADS)
        score = logits.masked_fill(self.future[:h,:h],-torch.inf).softmax(-1)
        x = x + self.project((score @ v).transpose(1,2).reshape(n,h,WIDTH))
        return x + self.ff(x)


class Transformer(nn.Module):
    def __init__(self, h):
        super().__init__()
        self.inp = nn.Linear(80,WIDTH)
        self.pos = nn.Parameter(torch.empty(1,h,WIDTH))
        nn.init.normal_(self.pos,std=.03)
        self.blocks = nn.Sequential(*(Block(h) for _ in range(DEPTH)))
        self.head = nn.Sequential(nn.LayerNorm(WIDTH),nn.Linear(WIDTH,3))

    def tokens(self,x):
        return self.blocks(self.inp(x)+self.pos[:,:x.size(1)])

    def forward(self,x):
        return self.head(self.tokens(x)[:,-1])


def pack(data, ix, z):
    h = HISTORY[z["name"]]
    raw = data["x"][ix[:, None]+torch.arange(1-h,1)]
    x = ((raw-z["mean"])/z["std"]).clamp(-10,10)
    f = data["f"][ix]
    # A single analytical estimate from the immediately preceding complete period.
    # It is only visible to the endpoint, never to an earlier token.
    aux = torch.zeros((len(ix),h,3),dtype=x.dtype)
    aux[:,-1] = f
    return torch.cat([x,aux],dim=2), f


def predict(net, data, ix, z):
    tokens, f = pack(data, ix, z)
    return net(tokens)+f


def restore(path, name, expected, plan):
    assert sha(path)==expected
    z = torch.load(path,map_location="cpu",weights_only=True)
    assert z["updates"]==UPDATES and z["name"]==name and z["plan"]==plan
    assert set(int(v["step"]) for v in z["optimizer"]["state"].values())=={UPDATES}
    with torch.random.fork_rng(devices=[]):
        model = Transformer(HISTORY[name])
    model.load_state_dict(z["weights"])
    model.eval().requires_grad_(False)
    assert digest(model)==z["final"]!=z["initial"]
    return model,z


@lru_cache(maxsize=6)
def frozen(name,seed):
    assert __debug__ and os.environ["CUDA_VISIBLE_DEVICES"]=="" and torch.get_num_threads()==1
    key = f"tx-train-{seed}"
    d = HOME/"jobs"/key
    receipt = read(HOME/"receipts"/(key+".json"))
    assert sha(d/"result.json")==receipt["result_sha"] and sha(d/"issued.json")==receipt["issued_sha"]
    row = read(d/"result.json")
    assert row["seed"]==seed and row["plan"]==sha(d/"tx_plan.json")
    plan = read(d/"tx_plan.json")
    assert plan["source"]["tx_model.py"]==sha(Path(__file__))
    assert plan["decision"]==sha(HOME/"src"/"decision.json")
    evidence = row["models"][name]
    assert row["reload"]["verified"][name]["exact"] and row["reload"]["verified"][name]["sha"]==evidence["sha"]
    net,z = restore(d/(name+".pt"),name,evidence["sha"],row["plan"])
    assert z["seed"]==seed and z["final"]==evidence["final"]
    return net, {k:z[k] for k in ("name","mean","std")}


class Sense(FrozenSense):
    """Identical call protocol to D005. The cache holds weights, never history."""
    def __init__(self,method="analytic",seed=4101):
        if method not in HISTORY:
            super().__init__(method,seed)
            return
        assert seed in (*SEEDS,"mean")
        self.method,self.seed,self.h = method,seed,HISTORY[method]
        self.weights = tuple(frozen(method,k) for k in (SEEDS if seed=="mean" else (seed,)))
        self.p = np.zeros((self.h,52))
        self.u = np.zeros((self.h,23))
        self.reset()

    @torch.inference_mode()
    def _infer(self,p,u,f):
        if self.method not in HISTORY:
            return super()._infer(p,u,f)
        data = dict(x=_features(p,u), f=torch.from_numpy(f.astype("f")))
        for part in torch.arange(self.h-1,len(p)).split(512):
            ys = [predict(net,data,part,z).numpy().astype(float) for net,z in self.weights]
            f[part.numpy()] = np.mean(ys,axis=0)
        return f
