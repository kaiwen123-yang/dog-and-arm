"""Preflight with an actual learned H06 checkpoint and native boundaries, without physics or optimizer steps."""
import argparse
import hashlib
import tempfile
from pathlib import Path
import numpy as np
import torch
from scripts.multimodal.mm04_de import instruction
from scripts.multimodal.mm05_common import read,write
from scripts.multimodal.mm06_main import package,deploy,identity,act,PRIV_DIM
from scripts.multimodal.mm06_native import Pool
from scripts.multimodal.mm06_reward import ROOT,OLD
from scripts.multimodal.mm06_policy import Group06,project
from scripts.multimodal.mm06_learner import Replay,Learner,FIELDS,critic_input

@torch.no_grad()
def check(seed):
    f=ROOT/f"H06-common/{seed}/resume.pt"
    # A single open of the atomically replaced checkpoint binds the hash to this exact loaded payload.
    blob=f.read_bytes();sha=hashlib.sha256(blob).hexdigest()
    points=read(OLD/"D/bank/ready.json")["points"]
    pt=next(x for x in points if x["tick"]==25)
    with tempfile.TemporaryDirectory(prefix="mm06-start-check-",dir=str(ROOT/"C")) as temp:
        tmp=Path(temp);common=tmp/"parent.pt";common.write_bytes(blob)
        ck=torch.load(common,map_location="cpu",weights_only=False)
        group=Group06(ck);ident=identity(common,group);policy=tmp/"deploy.pt"
        deploy(policy,common,sha,group.actor,"MM06-ABI-check",ident)
        loaded,actor,_=package(policy)
        points={}
        before=group.capture()
        word=instruction(pt["side"],pt["goal"]);j=dict(scene=pt["scene"],role="train",side=pt["side"],goal=pt["goal"],id="saved-boundary",method="MM06-start-check")
        with Pool(1) as pool:
            for label,args in (("frame0",("reset",j)),("old_handoff",("reset",j,pt["path"]))):
                group.reset({0:word})
                if label=="old_handoff":group.replay_prefix(0,pt)
                o=pool.rpc({0:args})[0];boundary=group.capture();feat=group.observe({0:o})
                target=act(group,feat,[0],group.actor)[0]
                loaded.restore(boundary);second=loaded.observe({0:o})
                restored=act(loaded,second,[0],actor)[0]
                if not all(np.array_equal(target[k],restored[k]) for k in ("state","act","action","causal","low_features150")):
                    raise ValueError("Deployment or causal prefix mismatch")
                snap=tmp/(label+".pkl.zst");pool.rpc({0:("capture",str(snap))})
                nxt=pool.rpc({0:("resume",str(snap))})[0]
                if not all(np.array_equal(nxt[k],o[k]) for k in ("p","prev","phi","priv","steps")):
                    raise ValueError("Native snapshot round-trip mismatch")
                l=Learner(actor,group.dim,PRIV_DIM,seed)
                state=torch.as_tensor(target["state"],device="cuda").unsqueeze(0)
                a=project(state,actor(state));action_diff=float((a-torch.as_tensor(target["act"],device="cuda")).abs().max())
                if action_diff>1e-6:raise ValueError("Mapped critic action differs from actual behavior")
                critic=critic_input(state,torch.tensor(o["priv"],device="cuda")[None],torch.tensor(target["low_features150"],device="cuda")[None],a)
                q1=l.q[0](critic)
                if q1.shape!=(1,1) or not q1.isfinite().all():raise ValueError("Invalid critic inputs")
                if set(l.pack())!={"actor","q","target","q_target","a_opt","q_opt","counts","noise","last"}:raise ValueError("Learner retention ABI changed")
                points[label]=dict(tick=o["tick"],causal_dim=len(target["state"]),privileged_dim=len(o["priv"]),
                    low_dim=len(target["low_features150"]),physical_actions=len(target["action"]),Q_input_dim=critic.shape[-1],
                    applied_max_abs_difference=action_diff,native_restore_exact=True,deploy_exact=True)
        # An isolated integer identity fixture exercises GPU ring wrap and restart. No fixture enters training.
        folders=[tmp/"ring-a",tmp/"ring-b"];rp=Replay([],limit=16);gen=np.random.default_rng(90)
        for number,n in enumerate((13,11)):
            data={k:np.arange(sum((13,11)[:number]),sum((13,11)[:number+1]),dtype="f4") for k in FIELDS}
            rp.put(folders[number],0,data);a=rp.batch(gen)
        reference=Replay(rp.pack(),limit=16);reference.cache_enabled=False
        for seed_test in (21,22):
            expected=reference.batch(np.random.default_rng(seed_test))
            recovered=Replay(rp.pack(),limit=16).batch(np.random.default_rng(seed_test))
            for result in (rp.batch(np.random.default_rng(seed_test)),recovered):
                if any(not torch.equal(result[k],expected[k]) for k in FIELDS):raise ValueError("Replay ring sampling drift")
        rec=dict(source=str(f),loaded_checkpoint_sha256=sha,common_updates=ck["updates"],seed=seed,
            source_class="live partially trained common parent, not selected best",boundaries=points,GPU_replay_wrap_and_reload_exact=True,
            new_physics_substeps=0,new_optimizer_updates=0)
        write(ROOT/f"C/start-check/{seed}.json",rec)
        print(rec,flush=True)
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--seed",type=int,required=True);check(ap.parse_args().seed)

