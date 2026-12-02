"""Read back a paid terminal Q9 sample and independently load its optimizer and actual neural input."""
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from scripts.multimodal.mm05_common import *
from scripts.multimodal.mm05_q import Q9


def run():
    parent=ROOT/"D/starter/M05-starter/1701/block1"
    cp=torch.load(parent/"full.pt",map_location="cpu",weights_only=False)
    if cp["learner"]["counts"]["actor_td3"]<1:raise RuntimeError("Wait for real TD3 actor updates")
    found=None
    for path in cp["replay_shards"]:
        with np.load(path) as f:
            ids=np.flatnonzero(f["terminated"]&(f["substeps"]<10))
            if len(ids):
                i=int(ids[0]);found={k:f[k][i] for k in f.files};break
    if found is None:raise ValueError("No short terminal in retained online buffer")
    meta=read(Path(path).parent/"identity.json")
    assert meta["source"]=="student" and meta["identity"]==cp["identity"]
    q=Q9(len(found["state"]),"cpu");q.load(cp["learner"])
    inp=torch.tensor(np.r_[found["state"],found["low_features150"],found["act"]][None],dtype=torch.float32)
    with torch.no_grad():qs=[float(model(inp)[0,0]) for model in q.critics]
    target=float(found["reward"]);loss=[float(F.smooth_l1_loss(torch.tensor(v),torch.tensor(target))) for v in qs]
    assert found["discount"]==0 and not found["truncated"] and np.isclose(sum(found["reward_terms"]),target)
    assert np.allclose(found["act"]*SCALE,found["high_request_applied"])
    write(ROOT/"A/online-Q9-loss.json",dict(shard=path,shard_sha=digest(path),row=i,observation_width=found["obs"].size,
         substeps=int(found["substeps"]),actual_dt=float(found["actual_dt"]),terminated=True,truncated=False,discount=0,
         Q_target=target,actual_loaded_twin_Q=qs,Huber_loss_by_critic=loss,failure_reason=str(found["failure_reason"]),
         applied23=found["physical_action_applied"].tolist(),applied9=found["high_request_applied"].tolist(),
         low_features_width=found["low_features150"].size,next_low_features_width=found["next_low_features150"].size,
         identity=cp["identity"],behavior_sha=meta["behavior_sha"],receipt_updates=cp["learner"]["counts"],
         optimizer_reloaded=True,active_environments=len(cp["sampler"]["paths"]),remaining_credit=cp["credit"],
         unconsumed_queue_ids=cp["unconsumed_queue_ids"],additional_physics=0,additional_updates=0))


if __name__=="__main__":run()
