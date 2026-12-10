"""Real-transition TD3 with an optional fitted one-step world model, never a formal scorer."""
from scripts.mm08.sequence import *
import copy
from functools import lru_cache
LIM=np.array([.003,.004]+[.004]*6+[.02],"f")
def mlp(i,o):
    return nn.Sequential(nn.Linear(i,192),nn.LayerNorm(192),nn.SiLU(),nn.Linear(192,128),nn.SiLU(),nn.Linear(128,o))
def delta_net():return nn.Sequential(mlp(120,9),nn.Tanh())
def world_net():return mlp(129,121)
@lru_cache(maxsize=5)
def delta_package(path,h):
    assert sha(path)==h
    cp=torch.load(path,map_location="cpu",weights_only=False);m=delta_net();m.load_state_dict(cp["actor"]);m.eval()
    return m,cp["parent"]
def load_delta(j):
    if j["residual"]=="zero":return lambda x:np.zeros(9,"f")
    net,h=delta_package(j["residual"],j["residual_sha"]);assert h==j["actor_sha"]
    @torch.no_grad()
    def predict(x):return net(torch.as_tensor(x)).numpy()*LIM
    return predict
def tensors(files,device):
    a=[];b=[]
    for p in files:
        t=np.load(p,allow_pickle=False)
        assert t.shape[1]==135 and np.isfinite(t).all()
        if len(t)<2:continue
        n=t.copy();n[:-1]=t[1:]
        active=t[:,-1]>0
        if active.any():a.append(t[active]);b.append(n[active])
    if not a:raise ValueError("no eligible transitions")
    z=torch.as_tensor(np.vstack(a),device=device);nz=torch.as_tensor(np.vstack(b),device=device)
    x=z[:,:120];act=(z[:,120:129]/torch.as_tensor(LIM,device=device)).clamp(-1,1)
    reward=z[:,129:133].sum(1,keepdim=True)
    cont=(1-z[:,133:134])*nz[:,134:135]
    return x,act,reward,nz[:,:120],cont
def fit_delta(directory,files,parent,imagined,steps=4096,device="cuda"):
    assert 0<steps<=4096
    torch.manual_seed(1801);torch.set_num_threads(1)
    directory.mkdir(exist_ok=True,parents=True)
    dest=directory/"residual.pt"
    identity_hash=key([(p.parent.name,sha(p)) for p in files])
    if dest.exists():
        ck=torch.load(dest,map_location="cpu",weights_only=False)
        assert ck["data"]==identity_hash and ck["parent"]==parent and ck["imagined"]==imagined
        return dest
    assert len(files)>=10 and len({str(p) for p in files})==len(files)
    train=tensors([p for i,p in enumerate(files) if i%5],device)
    held=tensors([p for i,p in enumerate(files) if not i%5],device)
    actor=delta_net().to(device);q1=mlp(129,1).to(device);q2=mlp(129,1).to(device)
    for p in actor[0][-1].parameters():nn.init.zeros_(p)
    at,qt1,qt2=[copy.deepcopy(m).requires_grad_(False) for m in (actor,q1,q2)]
    world=world_net().to(device)
    optw=torch.optim.AdamW(world.parameters(),lr=3e-4)
    optq=torch.optim.AdamW(list(q1.parameters())+list(q2.parameters()),lr=3e-4)
    opta=torch.optim.AdamW(actor.parameters(),lr=1e-4)
    nets=[actor,q1,q2,at,qt1,qt2,world];opts=[optw,optq,opta]
    rng=torch.Generator(device=device).manual_seed(1801)
    checkpoint=directory/"resume.pt";wu=u=0;imagined_samples=0
    if checkpoint.exists():
        ck=torch.load(checkpoint,map_location="cpu",weights_only=False)
        assert ck["data"]==identity_hash and ck["parent"]==parent
        for m,v in zip(nets,ck["nets"]):m.load_state_dict(v)
        for opt,v in zip(opts,ck["opts"]):opt.load_state_dict(v)
        rng.set_state(ck["rng"]);u=ck["u"];wu=ck["wu"];imagined_samples=ck["imagined"]
    def save():
        with atomic(checkpoint) as f:torch.save(dict(nets=[m.state_dict() for m in nets],opts=[m.state_dict() for m in opts],rng=rng.get_state(),u=u,wu=wu,parent=parent,data=identity_hash,imagined=imagined_samples),f)
        if (R/"STOP").exists():raise InterruptedError()
    def sample():
        i=torch.randint(len(train[0]),(256,),generator=rng,device=device)
        return [z[i] for z in train]
    errors=None
    if imagined:
        while wu<steps:
            x,a,r,n,c=sample()
            pred=world(torch.cat((x,a),1));loss=F.smooth_l1_loss(pred[:,:120],n-x)+F.smooth_l1_loss(pred[:,120:],r)
            optw.zero_grad(set_to_none=True);loss.backward();optw.step();wu+=1
            if wu%512==0:save()
        world.requires_grad_(False)
        with torch.no_grad():
            x,a,r,n,c=held;pred=world(torch.cat((x,a),1))
            errors=dict(state_mse=float((x+pred[:,:120]-n).square().mean()),reward_mse=float((pred[:,120:]-r).square().mean()),
                        persistence=float((x-n).square().mean()),zero_reward=float(r.square().mean()))
        write(directory/"world-validation.json",dict(**errors,updates=wu,independent_training_episodes=len(files[::5]),official=False))
        if errors["state_mse"]>=errors["persistence"] or errors["reward_mse"]>=errors["zero_reward"]:
            write(directory/"withheld.json",dict(reason="one-step validation did not beat persistence and zero reward",at=now()))
            return None
    while u<steps:
        x,a,r,n,c=sample()
        with torch.no_grad():
            ap=(at(n)+.1*torch.randn(a.shape,generator=rng,device=device).clamp(-2,2)).clamp(-1,1)
            xa=torch.cat((n,ap),1)
            target=r+.99*c*torch.minimum(qt1(xa),qt2(xa))
        xa=torch.cat((x,a),1)
        critic=F.smooth_l1_loss(q1(xa),target)+F.smooth_l1_loss(q2(xa),target)
        optq.zero_grad(set_to_none=True);critic.backward();optq.step()
        if u%2==0:
            action=actor(x);features=torch.cat((x,action),1)
            objective=q1(features).mean()
            if imagined:
                sim=world(features);sn=x+sim[:,:120]
                objective=.5*objective+.5*(sim[:,120:]+.99*c*qt1(torch.cat((sn,at(sn)),1))).mean()
                imagined_samples+=len(x)
            loss=-objective+.05*action.square().mean()+.25*(action-a).square().mean()
            opta.zero_grad(set_to_none=True);loss.backward();opta.step()
            with torch.no_grad():
                for m,tgt in [(actor,at),(q1,qt1),(q2,qt2)]:
                    for p,q in zip(m.parameters(),tgt.parameters()):q.lerp_(p,.005)
        u+=1
        if u%512==0:
            save();write(directory/"progress.json",dict(at=now(),updates=u,model_updates=wu,critic=float(critic.detach()),imagined=imagined_samples))
    if not all(torch.isfinite(p).all() for p in actor.parameters()):raise FloatingPointError()
    with atomic(dest) as f:torch.save(dict(actor=actor.state_dict(),parent=parent,data=identity_hash,imagined=imagined,imagined_samples=imagined_samples,
                        real_transitions=len(train[0]),updates=u,world_updates=wu,validation=errors),f)
    return dest
def entry_jobs(stage,role,scope,offset,n,stem):
    return [dict(name=f"{stem}-{i:03}",panel="entrance",role=role,split=scope,i=i) for i in range(offset,offset+n)]
def residual_experiment(parent,visual=False):
    role="visual_39_of_128" if visual else "G3";release(role)
    folder0=A/"downstream"/role/parent["actor_sha"]
    prefix="vis" if visual else "local"
    # Matched train rollouts only. Dev episodes are never used to fit a critic or dynamics model.
    if not visual:
        entries=entry_jobs("entrance",role,"train",320,64,"rlentry")
        run_list("rl-entries",entries)
    paths=[];train=[]
    for i in range(320,384):
        en=None if visual else f"rlentry-{i:03}"
        t=job(parent,prefix+"-explore",i,role,"train",en,record=True,explore=True)
        train.append(t);paths.append(R/"cases"/t["name"]/"transitions.npy")
    run_list(prefix+"-train-"+parent["actor_sha"][:12],train)
    variants={"parent":{},"zero":dict(residual="zero",residual_sha="zero")}
    capacity(19)
    for method in (("td3","wm") if visual else ("td3",)):
        ck=fit_delta(folder0/method,paths,parent["actor_sha"],method=="wm")
        if ck is not None:variants[method]=dict(residual=str(ck),residual_sha=sha(ck))
    scores={}
    for v,extra in variants.items():
        js=[job(parent,prefix+"-"+v,i,role,"dev",None if visual else f"g3dev-{i-128:03}",**extra) for i in (range(128) if visual else range(128,256))]
        if visual and v=="parent":
            js=[job(parent,"visual-dev",i,"G4","dev") for i in range(128)]
        rows=run_list(prefix+"-test-"+v+"-"+parent["actor_sha"][:12],js)
        scores[v]=score(rows)|dict(over5=sum(r["peak_force_N"]>5 for r in rows),opened=sum(r["events"]>=5 for r in rows),complete=sum(r["success"] for r in rows))
    parent_score=scores["parent"]
    if scores["zero"]!=parent_score:raise ValueError("zero residual differs from parent")
    for k in ("td3","wm"):
        if k in scores:
            v=scores[k];v["improvement_without_extra_overload"]=bool((v["complete"],v["opened"],v["grip"])>(parent_score["complete"],parent_score["opened"],parent_score["grip"]) and v["over5"]<=parent_score["over5"] and v["peak"]<=max(6.,parent_score["peak"]))
    write(folder0/"comparison.json",scores)
