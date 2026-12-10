"""Pilot comparison only. MM07 train labels are disjoint from P6-v2 and evaluation."""
import sys,subprocess,os
import numpy as np
from scripts.mm08.runtime import *
from scripts.mm08.control import *
from scripts.mm08.io8 import *
D=R/"L3/pilot-v1"
FAMILIES=("A","B-local","T-IK")
def prepare():
    import mujoco as mj
    from scripts.mm08.physical import World
    from scripts.multimodal.obs_actor import legal,language
    sources=[];data=[]
    for i in range(32):
        ep=O/f"runs/L1/b{i//4:02}/{i%4:04}/episode"
        spec=read(ep.parent/"spec.json")
        assert spec["draw"]["split"]=="train" and spec["controller"]=="teacher"
        sources.append(dict(id=spec["id"],sha=sha(ep/"metadata.json"),draw=spec["draw"]["id"]))
    assert len({x["draw"] for x in sources})==32
    seal(D/"sources.json",dict(sources=sources,teacher="old P6",seed=1801,frames="valid every fourth tick",code=sha(__file__)))
    for i,src in enumerate(sources):
        path=D/f"part-{i:02}.npz"
        if path.exists():continue
        ep=O/"runs"/src["id"]/"episode";job=read(ep.parent/"spec.json")["draw"]
        w=World(R,job);a=w.teacher.arm;mp=w.writer.mapping
        def array(k):return np.load(ep/(k+".npy"),mmap_mode="r")
        valid=array("high9_valid") & array("valid_transition")
        ids=np.flatnonzero(valid & (np.arange(len(valid))%4==0))
        t=array("t")[ids];age=t-array("image_t")[array("image_index")[ids]]
        legal_x=legal(array("proprio")[ids],array("previous_action")[ids],array("executor")[ids],np.tile(language(job["side"],job["goal"]),(len(ids),1)),age,np.full(len(ids),.02))
        oracle=array("oracle")[ids,:16];q=array("qpos")[ids]
        y=array("expert9")[ids].astype("f");yz=y.copy();yt=y.copy()
        scale,off=mp.scale[16:22],mp.offset[16:22]
        j=(q[:,a.ik.q]-off)/scale
        yz[:,2:8],mask=encode_local(j,y[:,2:8],scale,w.cfg.get("arm_joint_rate_rad_s",1.4))
        extra=[]
        for z,pose in enumerate(q):
            w.d.qpos[:]=pose;mj.mj_kinematics(w.m,w.d)
            g,rot=geom(a,w.d)
            extra.append(np.r_[g,rot.T@(w.d.xanchor[a.hinge]-w.d.site_xpos[a.handle_id]),0.])
            d=a.ik.d;d.qpos[:]=pose;d.qpos[a.ik.q]=off+scale*y[z,2:8];mj.mj_kinematics(w.m,d)
            delta=rot.T@(d.site_xpos[a.grasp_id]-w.d.site_xpos[a.grasp_id])
            dr=rot.T@d.site_xmat[a.grasp_id].reshape(3,3)@w.d.site_xmat[a.grasp_id].reshape(3,3).T@rot
            yt[z,2:8]=np.clip(np.r_[delta/.01,Rotation.from_matrix(dr).as_rotvec()/.05],-1,1)
        x=np.c_[legal_x,oracle,np.asarray(extra)].astype("f")
        assert x.shape[1]==111 and np.isfinite(x).all()
        with atomic(path) as f:np.savez(f,x=x,y=np.stack([y,yz,yt]),phase=array("judge_phase")[ids],clipped=mask)
        w.close();print(now(),"part",i,len(x),flush=True)
    seal(D/"lock.json",dict(sources=sha(D/"sources.json"),parts=[sha(D/f"part-{i:02}.npz") for i in range(32)],label="MM07 only",width=111))
def net():
    from torch import nn
    return nn.Sequential(nn.Linear(111,256),nn.SiLU(),nn.Linear(256,256),nn.SiLU(),nn.Linear(256,128),nn.SiLU(),nn.Linear(128,9),nn.Tanh())
def evaluate_plan(fam,rung,path,digest):
    jobs=[]
    for i in range(32):
        jobs.append(dict(name=f"pilot-{fam}-{rung}-{i:03}",role="evaluation",mode="dagger",stage=2,i=i,student_path=str(path),student_sha=digest,trace=i<4,video=i<4))
    seal(R/f"plans/pilot-{fam}-{rung}.json",jobs)
def train(fam):
    import torch
    torch.set_num_threads(1);torch.manual_seed(1801)
    folder=D/fam;folder.mkdir(exist_ok=True,parents=True)
    lock=read(D/"lock.json");parts=[]
    for i,h in enumerate(lock["parts"]):
        p=D/f"part-{i:02}.npz"
        assert sha(p)==h
        with np.load(p) as z:parts.append((z["x"],z["y"][FAMILIES.index(fam)],z["phase"],z["clipped"]))
    x,y,ph,clip=[np.concatenate(t) for t in zip(*parts)]
    scale=np.array([.07,.08]+[1.]*7,"f")
    mu=x.mean(0);std=x.std(0).clip(.001)
    X=torch.from_numpy((x-mu)/std).cuda();Y=torch.from_numpy(y/scale).cuda()
    model=net().cuda();opt=torch.optim.AdamW(model.parameters(),lr=.0006,fused=True)
    rng=torch.Generator(device="cuda").manual_seed(1801)
    u=0;checkpoint=folder/"resume.pt"
    if checkpoint.exists():
        state=torch.load(checkpoint,map_location="cpu",weights_only=False)
        assert state["data"]==key(lock) and state["family"]==fam
        model.load_state_dict(state["model"]);opt.load_state_dict(state["optimizer"]);rng.set_state(state["generator"]);u=state["updates"]
    weights=torch.tensor([.4,.4,1,1,1,1,1,1,1.5],device="cuda")
    bins=[torch.from_numpy(np.flatnonzero(ph==p)).cuda() for p in range(12)]
    assert all(len(v)>0 for v in bins)
    ids=torch.cat(bins);counts=torch.tensor([len(v) for v in bins],device="cuda");offset=counts.cumsum(0)-counts
    tic=time.monotonic();base=u
    while u<16384:
        b=torch.randint(12,(256,),device="cuda",generator=rng)
        idx=ids[offset[b]+(torch.rand(256,device="cuda",generator=rng)*counts[b]).long()]
        pred=model(X[idx]);loss=((pred-Y[idx]).square()*weights).mean()
        opt.zero_grad(set_to_none=True);loss.backward();opt.step();u+=1
        if u%256==0:
            loss_value=loss.item()
            if not np.isfinite(loss_value):raise FloatingPointError(fam)
            info=dict(at=now(),family=fam,updates=u,targets=u*256,seed=1801,loss=loss_value,rows=len(x),data=key(lock),clipped_axis_fraction=float(clip.mean()),
                unreachable_fraction=float(clip.any(1).mean()),updates_per_s=(u-base)/(time.monotonic()-tic),peak_allocated=torch.cuda.max_memory_allocated(),pid=os.getpid())
            write(folder/"progress.json",info);append(folder/"curve.jsonl",info)
            if u%1024==0:
                pkg=dict(**info,model=model.state_dict(),mean=mu,std=std,scale=scale,source="P6-v1 matched pilot; no P6-v2 or held-out labels")
                with atomic(checkpoint) as f:torch.save(pkg|dict(optimizer=opt.state_dict(),generator=rng.get_state()),f)
                if u in (4096,16384):
                    p=folder/f"u{u}.pt"
                    if not p.exists():
                        with atomic(p) as f:torch.save(pkg,f)
                    h=sha(p);write(p.with_suffix(".json"),info|dict(sha256=h))
                    evaluate_plan(fam,u,p,h);print(info,flush=True)
def deploy(job,w):
    import torch
    p=Path(job["student_path"]);assert sha(p)==job["student_sha"]
    pkg=torch.load(p,map_location="cpu",weights_only=False)
    m=net();m.load_state_dict(pkg["model"]);m.eval()
    @torch.inference_mode()
    def predict(o):
        x=(feature(w,o)-pkg["mean"])/pkg["std"]
        y=m(torch.from_numpy(x)).numpy()*pkg["scale"]
        mp=w.writer.mapping
        if pkg["family"]=="B-local":
            q=(o["p"][16:22]-mp.offset[16:22])/mp.scale[16:22]
            y[2:8]=local(q,y[2:8],mp.scale[16:22],w.cfg.get("arm_joint_rate_rad_s",1.4))
        elif pkg["family"]=="T-IK":
            y[2:8],failed=task_decode(w,y[2:8])
            w.ik_failures=getattr(w,"ik_failures",0)+int(failed)
        return y
    return predict,job["student_sha"]
def main():
    with mutex(D/"supervisor.lock",False):
        prepare()
        for group in [("A","B-local"),("T-IK",)]:
            if (R/"STOP").exists():return
            while not admit(memory(),4*G)[0] or gpu()["free_MiB"]<10000:
                if (R/"STOP").exists():return
                write(D/"waiting.json",dict(at=now(),reason="working set or GPU headroom",memory=memory(),gpu=gpu()))
                time.sleep(8)
            procs=[subprocess.Popen(["taskset","-c",str(20+i),sys.executable,"-u","-m","scripts.mm08.learner",v]) for i,v in enumerate(group)]
            codes=[p.wait() for p in procs]
            if any(codes):raise RuntimeError((group,codes))
        write(D/"done.json",dict(at=now(),families=FAMILIES,updates_each=16384))
if __name__=="__main__":
    if len(sys.argv)>1:train(sys.argv[1])
    else:main()

