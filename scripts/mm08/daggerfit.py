"""Fourth pilot: one aggregated correction round with valid legacy labels only."""
import torch
import numpy as np
from scripts.mm08.learner import net,D
from scripts.mm08.runtime import *
from scripts.mm08.io8 import *

def run():
    torch.set_num_threads(1)
    out=D/"A-dagger";out.mkdir(exist_ok=True,parents=True)
    parent=D/"A/u16384.pt"
    assert sha(parent)==read(parent.with_suffix(".json"))["sha256"]
    base=torch.load(parent,map_location="cpu",weights_only=False)
    src=[];x=[];y=[];stage=[]
    for i in range(64):
        p=R/f"cases/err-{i}/labels.npy";res=read(p.parent/"result.json")
        assert res["split"]=="train" and res["inherited"]==2 and res["actor_sha"]==REG["baseline_final"]["panels/A/1702/u524288/final"]
        a=np.load(p)
        assert a.shape==(res["paid"],122)
        v=a[a[:,120]==1]
        x.append(v[:,:111]);y.append(v[:,111:120]);stage.extend(v[:,121].astype(int).tolist())
        src.append(dict(id=res["id"],draw=res["draw"],sha=sha(p),valid=len(v),total=len(a)))
    assert len(set(z["draw"] for z in src))==64
    oldx=[];oldy=[]
    for i,h in enumerate(read(D/"lock.json")["parts"]):
        p=D/f"part-{i:02}.npz";assert sha(p)==h
        with np.load(p) as a:oldx.append(a["x"]);oldy.append(a["y"][0])
    from collections import Counter
    seal(out/"data.json",dict(behavior="frozen MM07 A1702/u524288 on teacher settle entries",parent=sha(parent),
        stages=dict(Counter(stage)),rows=sum(map(len,x)),samples=src,mixture="128 old teacher + 128 true student per update",pilot=4))
    m=net();m.load_state_dict(base["model"]);m.cuda()
    opt=torch.optim.AdamW(m.parameters(),lr=.00012,fused=True)
    rng=torch.Generator(device="cuda").manual_seed(1801)
    pairs=[(torch.from_numpy(((np.concatenate(a)-base["mean"])/base["std"]).astype("f")).cuda(),
            torch.from_numpy((np.concatenate(b)/base["scale"]).astype("f")).cuda()) for a,b in [(x,y),(oldx,oldy)]]
    checkpoint=out/"resume.pt";u=0
    if checkpoint.exists():
        t=torch.load(checkpoint,map_location="cpu",weights_only=False)
        assert t["data"]==sha(out/"data.json")
        u=t["updates"];m.load_state_dict(t["model"]);opt.load_state_dict(t["optimizer"]);rng.set_state(t["generator"])
    weights=torch.tensor([.4,.4,1,1,1,1,1,1,1.5],device="cuda")
    while u<16384:
        z=[];label=[]
        for a,b in pairs:
            idx=torch.randint(len(a),(128,),device="cuda",generator=rng)
            z.append(a[idx]);label.append(b[idx])
        loss=((m(torch.cat(z))-torch.cat(label)).square()*weights).mean()
        opt.zero_grad(set_to_none=True);loss.backward();opt.step();u+=1
        if u%256==0:
            f=float(loss.item());assert np.isfinite(f)
            meta=dict(at=now(),updates=u,targets=256*u,seed=1801,loss=f,family="A-dagger",data=sha(out/"data.json"),pid=os.getpid())
            append(out/"curve.jsonl",meta);write(out/"progress.json",meta)
            if u%1024==0:
                pkg=dict(**meta,model=m.state_dict(),mean=base["mean"],std=base["std"],scale=base["scale"])
                with atomic(checkpoint) as handle:torch.save(pkg|dict(optimizer=opt.state_dict(),generator=rng.get_state()),handle)
                if u in (4096,16384):
                    p=out/f"u{u}.pt"
                    with atomic(p) as handle:torch.save(pkg,handle)
                    h=sha(p);write(p.with_suffix(".json"),meta|dict(sha256=h))
                    seal(R/f"plans/relabel-{u}.json",[dict(name=f"relabel-{u}-{i:03}",mode="dagger",role="evaluation",stage=2,i=i,student_path=str(p),student_sha=h,trace=i<4) for i in range(32)])
                    print(meta,flush=True)
if __name__=="__main__":
    with mutex(D/"correction.lock",False):
        while not admit(memory(),2*G)[0] or gpu()["free_MiB"]<8000:
            if (R/"STOP").exists():raise SystemExit()
            time.sleep(8)
        run()
