"""MM08 qualified teacher, matched temporal policies and independent optimizer states."""
from scripts.mm08.runtime import *
from scripts.mm08.g2_data import DATA,gate
from scripts.mm08.io8 import *
import numpy as np
import torch,sys
from torch import nn
from torch.nn import functional as F
A=R/"advance"
FAMILIES=REG["variants"]
SEEDS=REG["seeds"]
RUNGS=REG["oracle_rungs"]
WINDOW=16
def actor():
    class Temporal(nn.Module):
        def __init__(self):
            super().__init__()
            self.input=nn.Sequential(nn.Linear(111,128),nn.LayerNorm(128),nn.SiLU())
            self.gru=nn.GRU(128,128,batch_first=True)
            self.head=nn.Sequential(nn.Linear(256,128),nn.SiLU(),nn.Linear(128,9),nn.Tanh())
        def forward(self,x):
            z=self.input(x)
            y,_=self.gru(z)
            return self.head(torch.cat([y[:,-1],z[:,-1]],1))
    return Temporal()
def folder(family,seed):return A/"models"/family/str(seed)
def batch_data(n,family):
    lock=read(DATA/f"lock-{n}.json")
    assert lock["g2"]==sha(R/"gates/G2.json") and len(lock["samples"])==n
    xx=[];yy=[];ph=[];eligible=[];start=[];offset=0
    for i,m in enumerate(lock["samples"]):
        p=DATA/f"train-{i:04}.npz"
        assert sha(p)==m["sha256"] and m["id"]==f"MM08-train-{i:06}"
        with np.load(p) as a:
            x=a["x"];xx.append(x);yy.append(a["y"][FAMILIES.index(family)]);ph.append(a["phase"])
            start.append(np.full(len(x),offset,np.int64));eligible.append(a["valid"]);offset+=len(x)
    x=np.concatenate(xx);y=np.concatenate(yy);phase=np.concatenate(ph);valid=np.concatenate(eligible)
    bins=[np.flatnonzero((phase==p)&valid) for p in range(12)]
    assert all(len(v) for v in bins)
    return x,y,np.concatenate(start),bins,key(lock)
def train(family,seed,rung):
    gate();assert family in FAMILIES and seed in SEEDS and rung in RUNGS
    torch.set_num_threads(1);torch.manual_seed(seed)
    torch.backends.cudnn.allow_tf32=False
    f=folder(family,seed);final=f/f"u{rung}.json"
    if final.exists():
        assert read(final)["sha256"]==sha(final.with_suffix(".pt"));return
    n=64 if rung==4096 else 256
    x,y,left,bins,data=batch_data(n,family)
    net=actor().cuda()
    rng=torch.Generator(device="cuda").manual_seed(seed)
    opt=torch.optim.AdamW(net.parameters(),lr=.0004,fused=True,weight_decay=.0001)
    mean=x.mean(0,dtype=np.float64).astype("f");std=x.std(0,dtype=np.float64).clip(.005).astype("f")
    scale=np.array([.07,.08]+[1.]*7,"f")
    resume=f/"resume.pt";u=0
    if resume.exists():
        obj=torch.load(resume,map_location="cpu",weights_only=False)
        assert obj["seed"]==seed and obj["family"]==family and obj["window"]==WINDOW
        u=obj["updates"];assert u<=rung and (obj["data"]==data or (u==4096 and n==256))
        net.load_state_dict(obj["model"]);opt.load_state_dict(obj["optimizer"])
        rng.set_state(obj["generator"]);mean=obj["mean"];std=obj["std"]
    assert u>=([0]+RUNGS)[RUNGS.index(rung)]
    X=torch.as_tensor(((x-mean)/std).clip(-10,10),device="cuda")
    Y=torch.as_tensor(y/scale,device="cuda")
    starts=torch.as_tensor(left,device="cuda")
    indexes=torch.as_tensor(np.concatenate(bins),device="cuda")
    sizes=torch.tensor([len(b) for b in bins],device="cuda")
    origin=sizes.cumsum(0)-sizes
    past=torch.arange(1-WINDOW,1,device="cuda")
    weights=torch.tensor([1.3,1.3,1.,1.,1.,1.,1.,1.,1.4],device="cuda")
    base=u;tic=time.monotonic()
    def persist(complete):
        pkt=dict(abi="mm08-gru-history16-v1",family=family,seed=seed,updates=u,targets=u*256,window=WINDOW,
                 data=data,train_trajectories=n,mean=mean,std=std,scale=scale,model=net.state_dict(),code=sha(__file__),g2=sha(R/"gates/G2.json"))
        with atomic(resume) as stream:torch.save(pkt|dict(optimizer=opt.state_dict(),generator=rng.get_state()),stream)
        if complete:
            p=final.with_suffix(".pt")
            if not p.exists():
                with atomic(p) as stream:torch.save(pkt,stream)
            check=torch.load(p,map_location="cpu",weights_only=False)
            assert check["updates"]==rung and check["family"]==family and check["seed"]==seed and check["data"]==data
            for name,t in net.state_dict().items():assert torch.equal(t.detach().cpu(),check["model"][name])
            write(final,dict(at=now(),family=family,seed=seed,updates=u,targets=u*256,sha256=sha(p),data=data,train_trajectories=n,
                             resume_at_save=sha(resume),label="G2 qualified P6-v2",source="training only"))
    while u<rung:
        if (R/"STOP").exists():persist(False);return
        b=torch.randint(12,(256,),device="cuda",generator=rng)
        ix=indexes[origin[b]+(torch.rand(256,device="cuda",generator=rng)*sizes[b]).long()]
        ticks=torch.maximum(ix[:,None]+past[None,:],starts[ix,None])
        pred=net(X[ticks])
        loss=(F.smooth_l1_loss(pred,Y[ix],reduction="none",beta=.025)*weights).mean()
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True);opt.step();u+=1
        if u%128==0:
            s=dict(at=now(),pid=os.getpid(),family=family,seed=seed,rung=rung,updates=u,targets=u*256,loss=float(loss.detach()),
                   rate=(u-base)/(time.monotonic()-tic),data=data,peak_MiB=round(torch.cuda.max_memory_allocated()/2**20))
            write(f/"progress.json",s);append(f/"curve.jsonl",s)
        if u%1024==0 and u<rung:persist(False)
    persist(True)
    print(now(),family,seed,rung,"reloaded",flush=True)
def train_group(rung,seeds):
    import subprocess
    gate()
    for seed in seeds:
        jobs=[v for v in FAMILIES if not (folder(v,seed)/f"u{rung}.json").exists()]
        if not jobs:continue
        while not admit(memory(),5*G)[0] or gpu()["free_MiB"]<12500:
            if (R/"STOP").exists():return
            write(A/"train-status.json",dict(at=now(),state="waiting",rung=rung,seed=seed,reason="memory or GPU pressure"));time.sleep(10)
        group=[subprocess.Popen(["taskset","-c",str(19+j),sys.executable,"-u","-m","scripts.mm08.formal","fit",v,str(seed),str(rung)]) for j,v in enumerate(jobs)]
        write(A/"train-status.json",dict(at=now(),state="training",pids=[p.pid for p in group],seed=seed,rung=rung,families=jobs))
        codes=[p.wait() for p in group]
        assert not any(codes),codes
    write(A/"train-status.json",dict(at=now(),state="rung-complete",rung=rung,seeds=seeds))
if __name__=="__main__":
    if sys.argv[1]=="fit":
        fam,s,r=sys.argv[2:];s=int(s);r=int(r)
        with mutex(folder(fam,s)/"fit.lock",False):train(fam,s,r)
    else:
        with mutex(A/"train.lock",False):train_group(int(sys.argv[1]),SEEDS)
