"""D006 fixed-budget matched supervised learning with independent checkpoint audit."""
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import time

import torch
from torch import nn
from sense import WEIGHTS
from force_data import JOBS, SRC, dataset, manifest, read, sha
from force_run import SEEDS, BATCH, UPDATES, digest, parents, put, reload_model, status
from tx_model import HOME, HISTORY, WIDTH, HEADS, DEPTH, Transformer, pack, predict, restore

S = HOME/"src"


def matched(seed):
    d = JOBS/f"force-mixed-train-{seed}"
    previous = read(d/"result.json")
    assert sha(d/"result.json")==read(JOBS.parent/"receipts"/(d.name+".json"))["result_sha"]
    plan = read(d/"force_plan.json")
    assert sha(d/"force_plan.json")==previous["plan"] and plan["seed"]==seed
    assert plan["panel"]=="mixed" and plan["budget"]==UPDATES and plan["batch"]==BATCH
    assert all(sha(SRC/k)==v for k,v in plan["source"].items())
    rows = manifest(parents("mixed","train"),"train")
    assert len(rows)==36 and len({r["root"] for r in rows})==4 and plan["parents"]==rows
    for r in rows:
        assert r["receipt"]==read(JOBS.parent/"receipts"/(r["key"]+".json"))["result_sha"]
    x, y, idx, _ = dataset(rows)
    assert len(idx)==previous["train_windows"]
    rng = torch.Generator().manual_seed(seed)
    draws = torch.stack([torch.randint(len(idx),(BATCH,),generator=rng) for _ in range(UPDATES)])
    baselines = {}
    for h in HISTORY.values():
        tag = f"body{h}"
        _, z = reload_model(d/(tag+".pt"),tag,WEIGHTS[tag][seed],previous["plan"])
        assert torch.equal(z["rng"],rng.get_state()) and z["seed"]==seed
        assert torch.equal(z["mean"],x["x"].mean(0))
        assert torch.equal(z["std"],x["x"].std(0).clamp_min(1.e-5))
        baselines[h] = z
    plan = dict(seed=seed, parents=rows, training_windows=len(idx), batch=BATCH, budget=UPDATES,
                architecture=dict(histories=HISTORY, heads=HEADS, width=WIDTH, depth=DEPTH,
                                  position="learned absolute within window", mask="causal upper triangular",
                                  inputs="77 D004 public channels plus three analytical features on last token",
                                  output="last token three-axis residual plus current analytical vector"),
                optimizer="AdamW", lr=.002, loss="SmoothL1 beta=0.2", gradient_norm_clip=1.,
                torch=str(torch.__version__), label="previous complete 20 ms net force rotated to starting body axes",
                decision=sha(S/"decision.json"),source={k:sha(S/k) for k in ("tx_run.py","tx_model.py")},
                d004_train_plan=previous["plan"], d004_result=sha(d/"result.json"),
                d004_weights={k:WEIGHTS[k][seed] for k in WEIGHTS}, rng_state_equal=True,
                normalization_equal=True, fixed_final_update=True, unique_draw_indices=len(torch.unique(draws)),
                draw_sha256=hashlib.sha256(draws.numpy().tobytes()).hexdigest(),
                endpoint_sha256=hashlib.sha256(idx.numpy().tobytes()).hexdigest())
    return plan,x,y,idx,draws,baselines


@torch.no_grad()
def audit(d):
    plan,x,y,idx,draws,baselines = matched(read(d/"tx_plan.json")["seed"])
    assert plan==read(d/"tx_plan.json")
    verify = {}
    for name, evidence in read(d/"trained.json").items():
        net,z = restore(d/(name+".pt"),name,evidence["sha"],sha(d/"tx_plan.json"))
        assert z["seed"]==plan["seed"] and z["writer_pid"]!=os.getpid()
        assert torch.equal(z["std"],baselines[HISTORY[name]]["std"])
        assert torch.equal(z["mean"],baselines[HISTORY[name]]["mean"])
        anchors = idx[z["anchor_ix"]]
        outputs = predict(net,x,anchors,z)
        assert torch.equal(outputs,z["anchor"])
        tokens, _ = pack(x,anchors,z)
        reference = net.tokens(tokens)
        leaks = []
        for cut in range(1,HISTORY[name]):
            masked = tokens.clone()
            masked[:,cut:] = -masked[:,cut:] + 1.5
            leaks.append(float((net.tokens(masked)[:,:cut]-reference[:,:cut]).abs().max()))
        assert max(leaks)<1.e-6
        verify[name] = dict(sha=evidence["sha"],verified_steps=z["updates"],exact=True,
                            max_anchor_delta=float((outputs-z["anchor"]).abs().max()),
                            max_mask_error=max(leaks),tested_cuts=len(leaks),writer_pid=z["writer_pid"])
    assert verify.keys()==HISTORY.keys()
    put(d/"reload.json",dict(pid=os.getpid(),verified=verify))


def train(key,d,seed):
    t0 = time.monotonic()
    put(d/"progress.json",status(key,0,stage="D004 mixed identity and draw check"))
    plan,x,y,idx,draws,baselines = matched(seed)
    pp = d/"tx_plan.json"
    if pp.exists():
        assert read(pp)==plan
    else:
        put(pp,plan)
    results = {}
    for i,(name,h) in enumerate(HISTORY.items()):
        torch.manual_seed(seed)
        net = Transformer(h)
        opt = torch.optim.AdamW(net.parameters(),lr=.002)
        path = d/(name+".pt")
        z = dict(seed=seed, name=name, plan=sha(pp), initial=digest(net), updates=0, curve=[],
                 mean=baselines[h]["mean"],std=baselines[h]["std"],
                 anchor_ix=torch.linspace(0,len(idx)-1,64).long())
        if path.exists():
            saved = torch.load(path,map_location="cpu",weights_only=True)
            assert all(z[k]==saved[k] for k in ("seed","name","plan","initial"))
            z = saved
            net.load_state_dict(z["weights"])
            opt.load_state_dict(z["optimizer"])
            assert digest(net)==z["final"]
        for step in range(z["updates"]+1,UPDATES+1):
            sample = draws[step-1]
            p = predict(net,x,idx[sample],z)
            loss = nn.functional.smooth_l1_loss(p,y[sample],beta=.2)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            if step==1 or step%128==0:
                assert {int(v["step"]) for v in opt.state.values()}=={step}
                with torch.no_grad():
                    anchor = predict(net,x,idx[z["anchor_ix"]],z)
                z["curve"].append([step,float(loss.detach())])
                z.update(final=digest(net),updates=step,anchor=anchor,weights=net.state_dict(),
                         optimizer=opt.state_dict(),writer_pid=os.getpid())
                assert z["initial"]!=z["final"] and torch.isfinite(anchor).all()
                put(path,z)
                put(d/"progress.json",status(key,i*UPDATES+step,network=name,seed=seed,
                                               windows=len(idx),loss=z["curve"][-1][1],step=step))
        results[name] = {k:z[k] for k in ("initial","final","updates","curve")} | dict(
            sha=sha(path), parameters=sum(v.numel() for v in net.parameters()),bytes=path.stat().st_size)
    put(d/"trained.json",results)
    subprocess.run([sys.executable,"-B",__file__,"--audit",str(d)],check=True)
    report = read(d/"reload.json")
    updates = sum(v["verified_steps"] for v in report["verified"].values())
    assert updates==len(HISTORY)*UPDATES
    put(d/"result.json",status(key,updates,seed=seed,plan=sha(pp),models=results,reload=report,
        qualified=True,train_windows=len(idx),distinct_train_roots=4,draw_sha256=plan["draw_sha256"],
        d004_match=True,wall_s=time.monotonic()-t0))


if __name__=="__main__":
    assert __debug__ and not os.environ["CUDA_VISIBLE_DEVICES"] and torch.get_num_threads()==1
    decision = read(S/"decision.json")
    assert decision["decision_id"]=="IROS-D006" and decision["allow_new_training"]
    assert decision["allowed_simulation_only"] and not decision["formal_tests"] and not decision["real_hardware"]
    torch.use_deterministic_algorithms(True)
    key, d = sys.argv[1],Path(sys.argv[2])
    if key=="--audit":
        audit(d)
    else:
        assert d==HOME/"jobs"/key and not (d/"result.json").exists()
        if key in ("tx-eval","tx-shift"):
            from tx_eval import evaluate
            evaluate(key,d)
        else:
            assert key in {f"tx-train-{s}" for s in SEEDS}
            train(key,d,int(key.rsplit("-",1)[1]))
