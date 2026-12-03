"""One bounded offline IQL control per seed; use only unique committed MM06 student transitions."""
import fcntl
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from scripts.multimodal.mm03_a_train import save
from scripts.multimodal.mm04_de_learning import net
from scripts.multimodal.mm05_common import read,write,digest,signature
from scripts.multimodal.mm06_reward import ROOT
from scripts.multimodal.mm06_learner import Replay,Learner,critic_input
from scripts.multimodal.mm06_main import folder_for,package,deploy,PRIV_DIM,BLOCK

def run(seed):
    base=ROOT/f"C/IQL/{seed}";base.mkdir(parents=True,exist_ok=True)
    with (base/"writer.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        return fit(seed,base)

def fit(seed,base):
    if (base/"complete.json").exists():return
    from scripts.multimodal.mm06_policy import Group06
    manifest=[];identity=None
    for method in ("M06-BC","M06-RL","M06-CUR"):
        for block in (1,2):
            folder=folder_for(method,seed,block);out=read(folder/"complete.json")
            if out["paid"]["students"]!=BLOCK:raise ValueError("Incomplete student corpus")
            p=torch.load(folder/"deploy.pt",map_location="cpu",weights_only=False)
            if identity is not None and identity!=p["identity"]:raise ValueError("IQL mixed source ABI")
            identity=p["identity"]
            manifest.append(dict(method=method,block=block,rows=BLOCK,columns=str(folder/"replay"),
                deploy_sha=out["deploy_sha"],checkpoint_sha=out["full_sha"]))
    sha=signature(manifest)
    if (base/"manifest.json").exists() and read(base/"manifest.json")["sha"]!=sha:raise ValueError("IQL data drift")
    write(base/"manifest.json",dict(sha=sha,segments=manifest,unique_decisions=6*BLOCK,source="all committed student row IDs, no repeated initializations"))
    group=Group06(identity["common"])
    torch.manual_seed(seed+836);draw=np.random.default_rng(seed+899)
    l=Learner(group.actor,group.dim,PRIV_DIM,seed+234)
    value=net(group.dim+PRIV_DIM+150,1).cuda()
    opt=torch.optim.Adam(value.parameters(),lr=.0003,fused=True)
    replay=Replay([(x["columns"],x["rows"]) for x in manifest],limit=6*BLOCK)
    path=base/"full.pt";upto=0;stats=np.zeros((12,4),float)
    if path.exists():
        old=torch.load(path,map_location="cpu",weights_only=False)
        if old["sha"]!=sha:raise ValueError("IQL restore mismatch")
        l.load(old["learner"]);value.load_state_dict(old["V"]);opt.load_state_dict(old["V_opt"])
        draw.bit_generator.state=old["draw"];torch.cuda.set_rng_state(old["cuda_rng"]);torch.set_rng_state(old["torch_rng"])
        stats=old["phase_stats"];upto=old["updates"]
    while upto<4096:
        end=min(upto+32,4096);guard=base/f"steps/{end:05d}.json"
        if guard.exists():raise RuntimeError(f"IQL optimizer interruption, previous {upto} retained; unknown additional 0..32 Q/V/Actor each. {guard}")
        write(guard,dict(before=upto,max_updates_of_each=end-upto,unique_corpus_sha=sha))
        while upto<end:
            b=replay.batch(draw);s=b["state"];obs=torch.cat((s,b["priv"],b["low_features150"]),1)
            inp=critic_input(s,b["priv"],b["low_features150"],b["act"])
            with torch.no_grad():
                v_next=value(torch.cat((b["next"],b["next_priv"],b["next_low_features150"]),1))[:,0]
                target=b["reward"]+b["discount"]*v_next
                qt=torch.minimum(l.q_target[0](inp)[:,0],l.q_target[1](inp)[:,0])
            v=value(obs)[:,0];err=qt-v
            v_loss=(torch.where(err>=0,.7,.3)*err.square()).mean()
            opt.zero_grad(set_to_none=True);v_loss.backward();opt.step()
            q_loss=sum(F.smooth_l1_loss(q(inp)[:,0],target) for q in l.q)
            l.q_opt.zero_grad(set_to_none=True);q_loss.backward();l.q_opt.step()
            weight=(3.*err.detach()).clamp(max=np.log(100.)).exp()
            # The stored proposal coordinates are the executed action's normalized inverse
            # wherever the feasible interval has width. Zero-width actuator coordinates drop out.
            mask=(s[:,-9:]-s[:,-18:-9]>1e-7)
            mean=l.actor(s)
            nll=((mean-b["proposal"]).square()/(2*.15**2)*mask).sum(1)/mask.sum(1).clamp_min(1)
            loss=(weight*nll).mean()
            l.a_opt.zero_grad(set_to_none=True);loss.backward();l.a_opt.step();l.soft_update()
            with torch.no_grad():
                phase=b["phase"].long().clamp(0,11)
                for j,channel in enumerate((torch.ones_like(weight),weight,weight.square(),(err<0).float())):
                    stats[:,j]+=torch.bincount(phase,weights=channel,minlength=12).cpu().numpy()
            upto+=1
        save(path,dict(sha=sha,updates=upto,learner=l.pack(),V=value.state_dict(),V_opt=opt.state_dict(),
             draw=draw.bit_generator.state,phase_stats=stats,torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state()))
        write(base/"progress.json",dict(Q=upto,V=upto,actor=upto,new_decisions=0,stage_weight_stats=stats))
    out=base/"deploy.pt";deploy(out,identity["common"],identity["common_sha"],l.actor,"M06-IQL",identity)
    write(base/"complete.json",dict(sha=sha,deploy=str(out),deploy_sha=digest(out),Q=upto,V=upto,actor=upto,
         expectile=.7,exponential_beta=3.,weight_cap=100.,fixed_coordinate_sigma=.15,negative_advantage_rows=int(stats[:,3].sum()),
         stage_weight_stats=stats,stage_stats_fields=["draws","sum_weight","sum_weight_squared","negative_advantage_draws"],
         stage_ESS=list(stats[:,1]**2/np.maximum(stats[:,2],1e-12)),unique_decisions=6*BLOCK,new_decisions=0))

