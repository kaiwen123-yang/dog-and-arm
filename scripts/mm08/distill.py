"""Frozen Oracle distillation. At deployment only legal features and wrist recurrent estimates enter the actor."""
from scripts.mm08.sequence import *
from scripts.mm08.panel import load,decode
from scripts.mm08.control import enable
from scripts.mm07.sensors import load_vision
from scripts.multimodal.obs_native import World
from scripts.mm08.physical import split
import mujoco as mj
def label_episode(i,mentor,vision,dev):
    # Reconstruct sensor exposures from saved train-only trajectories with the original appearance.
    src=R/f"cases/newlabels-{i:04}"
    sample=read(src/"result.json")
    j=split("train")[i]
    assert sample["split"]=="train" and sample["draw"]==j["id"]
    w=World(R,j);enable(w,.003)
    try:
        with np.load(src/"motion.npz") as m:q=m["qpos"][:-1];v=m["qvel"][:-1]
        labels=np.load(src/"labels.npy");x=labels[:,:111];clock=np.arange(0,len(x),5)
        visual=[];h=None
        with torch.inference_mode():
            for b in range(0,len(clock),32):
                ix=clock[b:b+32]
                images=[w.writer.sensors.image(q[t],v[t]) for t in ix]
                rgb,depth,mask=[torch.as_tensor(np.stack(a),device=dev) for a in zip(*images)]
                z=vision.features(rgb,depth,mask)
                for t,f in zip(ix,z):
                    p,_,h=vision.sequence(f[None,None],torch.as_tensor(x[t,:83],device=dev)[None,None],h)
                    visual.append(torch.cat([p[0,0],h[0,0,:15]]).cpu().numpy())
        inputs=np.c_[x[:,:85],np.repeat(visual,5,axis=0)[:len(x)],np.zeros(len(x))].astype("f")
        oracle,pkg=mentor
        actions=[]
        with torch.inference_mode():
            for start in range(0,len(x),256):
                k=np.arange(start,min(start+256,len(x)))
                windows=np.maximum(k[:,None]+np.arange(1-WINDOW,1)[None,:],0)
                z=oracle(torch.as_tensor(((x[windows]-pkg["mean"])/pkg["std"]).clip(-10,10),device=dev)).cpu().numpy()*pkg["scale"]
                for idx,y in zip(k,z):
                    s=w.teacher.scratch;s.qpos[:]=q[idx];mj.mj_kinematics(w.m,s)
                    actions.append(decode(w,dict(p=x[idx,:52]),y,pkg["family"]))
        return inputs,np.stack(actions),labels[:,121].astype(int)
    finally:w.close()
def distill(parent,steps=16384):
    assert 0<steps<=REG["additional_learner_update_caps"]["visual_distillation_total"]
    approve=read(A/"release/G4.json")
    assert approve["passed"] and parent["actor_sha"] in approve["policies"]
    out=A/"distill"/parent["actor_sha"];out.mkdir(parents=True,exist_ok=True)
    protocol=out/"protocol.json"
    if not protocol.exists():
        candidates=sorted((R/"L5/E0-wide-v1").glob("u*.pt"),key=lambda p:int(p.stem[1:]))
        assert candidates
        p=candidates[-1]
        seal(protocol,dict(vision=str(p),vision_sha=sha(p),oracle=parent["actor_sha"],train=list(range(64)),steps=steps))
    desc=read(protocol);assert sha(desc["vision"])==desc["vision_sha"]
    torch.set_num_threads(1);torch.manual_seed(1801)
    vnet,_=load_vision(desc["vision"],"cuda")
    mentor,pkg=load(parent["model"],parent["actor_sha"])
    import copy
    mentor=copy.deepcopy(mentor).cuda().eval()
    inputs=[];labels=[];ph=[];starts=[];offset=0
    for i in desc["train"]:
        p=out/f"data-{i:03}.npz"
        if not p.exists():
            x,y,f=label_episode(i,(mentor,pkg),vnet,"cuda")
            with atomic(p) as handle:np.savez(handle,x=x,y=y,phase=f)
        with np.load(p) as z:
            inputs.append(z["x"]);labels.append(z["y"]);ph.append(z["phase"])
            starts.append(np.full(len(z["x"]),offset,np.int64));offset+=len(z["x"])
        write(out/"progress.json",dict(at=now(),teacher_episodes=len(inputs),rows=offset))
    x=np.vstack(inputs);phase=np.concatenate(ph)
    mean=x.mean(0);std=x.std(0).clip(.005);sc=np.array([.07,.08]+[1.]*7,"f")
    X=torch.as_tensor(((x-mean)/std).clip(-10,10),device="cuda")
    Y=torch.as_tensor(np.vstack(labels)/sc,device="cuda")
    start=torch.as_tensor(np.concatenate(starts),device="cuda")
    net=actor().cuda();opt=torch.optim.AdamW(net.parameters(),lr=.0004,fused=True)
    rng=torch.Generator(device="cuda").manual_seed(1801);u=0;resume=out/"resume.pt"
    if resume.exists():
        ck=torch.load(resume,weights_only=False,map_location="cpu")
        assert ck["data"]==key(desc)
        net.load_state_dict(ck["model"]);opt.load_state_dict(ck["optimizer"]);rng.set_state(ck["rng"]);u=ck["updates"]
    while u<steps:
        ix=torch.randint(len(x),(256,),device="cuda",generator=rng)
        tx=torch.maximum(ix[:,None]+torch.arange(1-WINDOW,1,device="cuda"),start[ix,None])
        loss=F.smooth_l1_loss(net(X[tx]),Y[ix],beta=.025)
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step();u+=1
        if u%512==0 or u==steps:
            weights=dict(abi="mm08-gru-history16-v1",family="A",seed=1801,updates=u,window=WINDOW,mean=mean,std=std,scale=sc,model=net.state_dict(),
                         g2=sha(R/"gates/G2.json"),data=key(desc),vision=desc["vision_sha"],mentor=desc["oracle"])
            with atomic(resume) as f:torch.save(weights|dict(optimizer=opt.state_dict(),rng=rng.get_state()),f)
            write(out/"progress.json",dict(at=now(),updates=u,loss=float(loss.detach()),teacher_episodes=len(inputs)))
            if (R/"STOP").exists():raise InterruptedError()
    path=out/f"visual-u{steps}.pt"
    if not path.exists():
        with atomic(path) as f:torch.save(weights,f)
    return dict(family="A",seed=1801,rung=steps,model=str(path),actor_sha=sha(path),visual=True,vision=desc["vision"],vision_sha=desc["vision_sha"])
