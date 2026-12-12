"""Fixed-budget causal force learning. No environment stepping or controller access."""
import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import torch
from torch import nn
from force_data import SRC, JOBS, TASKS, dataset, manifest, read, sha

UPDATES, BATCH = 512, 128
SEEDS = (4101, 4102, 4103)
# Feature, shared analytical skip (if any), number of pre-decision states.
# All residual estimators use one extra two-state analytical observation, even H=1.
MODELS = {
    "body9": ("x", "f", 9),
    "arm9": ("arm", "arm_f", 9),
    "body1": ("x", "f", 1),
    "body5": ("x", "f", 5),
    "body17": ("x", "f", 17),
    "direct9": ("x", None, 9),
    "clock": ("clock", None, 1),
}


def parents(panel, split):
    if panel == "nominal":
        return [f"domain-{split}-{t}-00-nominal" for t in TASKS]
    from force_panels import parent_names
    return parent_names(panel, split)


def put(path, obj):
    tmp = path.with_suffix(".writing")
    with tmp.open("wb") as f:
        if path.suffix == ".pt":
            torch.save(obj, f)
        else:
            f.write(json.dumps(obj, allow_nan=False, sort_keys=True).encode())
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def status(key, updates, **kw):
    return dict(key=key, pid=os.getpid(), physics_steps=0, training_updates=updates,
                at=datetime.datetime.now().astimezone().isoformat(), **kw)


def digest(net):
    return hashlib.sha256(b"".join(p.detach().numpy().tobytes() for p in net.parameters())).hexdigest()


def network(n, h):
    # Single valid temporal convolution, followed by two pointwise layers.
    return nn.Sequential(nn.Conv1d(n, 48, h), nn.Flatten(), nn.SiLU(),
                         nn.Linear(48, 32), nn.SiLU(), nn.Linear(32, 3))


def predict(net, data, ix, z):
    src, skip, h = MODELS[z["name"]]
    raw = data[src][ix[:, None] + torch.arange(1-h, 1)]
    x = ((raw-z["mean"])/z["std"]).clamp(-10, 10)
    if skip:
        a = data[skip][ix]
        # Only the current analytical estimate is appended. Earlier raw states
        # cannot indirectly introduce an additional state through a previous fit.
        x = torch.cat([x, a[:, None, :].expand(-1, h, -1)], dim=2)
    y = net(x.transpose(1, 2))
    return y + a if skip else y


def reload_model(path, name, expected, plan):
    assert sha(path) == expected
    z = torch.load(path, map_location="cpu", weights_only=True)
    assert z["name"] == name and z["plan"] == plan and z["updates"] == UPDATES
    assert {int(v["step"]) for v in z["optimizer"]["state"].values()} == {UPDATES}
    model = network(z["dim"], MODELS[name][2])
    model.load_state_dict(z["weights"])
    model.eval()
    assert digest(model) == z["final"] != z["initial"]
    return model, z


@torch.no_grad()
def audit(d):
    """Fresh process. Read only training parents and the saved checkpoint bytes."""
    p = read(d/"force_plan.json")
    rows = manifest(parents(p["panel"], "train"), "train")
    assert rows == p["parents"]
    inputs, _, idx, _ = dataset(rows)
    metrics = {}
    for name, s in read(d/"trained.json").items():
        net, z = reload_model(d/(name+".pt"), name, s["sha"], sha(d/"force_plan.json"))
        assert z["seed"] == p["seed"] and z["writer_pid"] != os.getpid()
        actual = predict(net, inputs, idx[z["anchor_ix"]], z)
        assert torch.equal(actual, z["anchor"])
        metrics[name] = dict(exact=True, delta_max=float((actual-z["anchor"]).abs().max()),
                             verified_steps=z["updates"], sha=s["sha"], writer=z["writer_pid"])
    assert metrics.keys() == MODELS.keys()
    put(d/"reload.json", dict(pid=os.getpid(), verified=metrics))


def train(key, d, panel, seed):
    rows = manifest(parents(panel, "train"), "train")
    plan = dict(panel=panel, seed=seed, parents=rows, models={k: list(v) for k, v in MODELS.items()},
                budget=UPDATES, batch=BATCH, optimizer="AdamW", lr=.002, loss="SmoothL1(beta=0.2)",
                sampler="shared uniform training windows with replacement", first_tick=16,
                skip="previous complete two-state interval including H=1. arm9 zeros both gyro samples",
                labels="previous 10 x 2 ms mean net force on robot in starting body axes",
                controller=False, checkpoint_selection="fixed final update, no tuning", torch=str(torch.__version__),
                decision=sha(SRC/"decision.json"), source={a: sha(SRC/a) for a in ("force_run.py","force_data.py")})
    pp = d/"force_plan.json"
    if pp.exists():
        assert read(pp) == plan
    else:
        put(pp, plan)
    x, y, idx, meta = dataset(rows)
    coverage = {m["key"]: dict(windows=m["windows"], root=m["root"], full=m["full"],
                               masks={a: int(b.sum()) for a, b in masks.items()}) for m, masks in meta}
    if not all(any(r["masks"].get(k, 0) for r in coverage.values()) for k in ("moving", "loaded")):
        put(d/"result.json", status(key, 0, seed=seed, coverage=coverage, failure="insufficient_train_coverage"))
        return
    trained = {}
    for i, (name, (src, skip, h)) in enumerate(MODELS.items()):
        torch.manual_seed(seed)
        dim = x[src].shape[1] + (3 if skip else 0)
        net = network(dim, h)
        opt = torch.optim.AdamW(net.parameters(), lr=.002)
        rng = torch.Generator().manual_seed(seed)
        z = dict(name=name, dim=dim, seed=seed, plan=sha(pp), initial=digest(net),
                 mean=x[src].mean(0), std=x[src].std(0).clamp_min(1e-5),
                 updates=0, curve=[], anchor_ix=torch.linspace(0,len(idx)-1,64).long())
        path = d/(name+".pt")
        if path.exists():
            saved = torch.load(path, map_location="cpu", weights_only=True)
            assert all(z[k] == saved[k] for k in ("name", "seed", "plan", "initial"))
            z = saved
            net.load_state_dict(z["weights"])
            opt.load_state_dict(z["optimizer"])
            rng.set_state(z["rng"])
            assert z["final"] == digest(net)
        for step in range(z["updates"]+1, UPDATES+1):
            sample = torch.randint(len(idx), (BATCH,), generator=rng)
            out = predict(net, x, idx[sample], z)
            loss = nn.functional.smooth_l1_loss(out, y[sample], beta=.2)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            if step == 1 or step % 128 == 0:
                assert {int(v["step"]) for v in opt.state.values()} == {step}
                with torch.no_grad():
                    anchor = predict(net, x, idx[z["anchor_ix"]], z)
                z["curve"].append([step, float(loss.detach())])
                z.update(final=digest(net), updates=step, anchor=anchor, weights=net.state_dict(),
                         optimizer=opt.state_dict(), rng=rng.get_state(), writer_pid=os.getpid())
                assert z["initial"] != z["final"] and torch.isfinite(anchor).all()
                put(path, z)
                put(d/"progress.json", status(key, i*UPDATES + step, network=name, step=step,
                                               windows=len(idx), seed=seed, loss=z["curve"][-1][1]))
        trained[name] = {k: z[k] for k in ("initial", "final", "updates", "curve")} | {"sha": sha(path)}
    put(d/"trained.json", trained)
    subprocess.run([sys.executable, "-B", __file__, "--audit", str(d)], check=True)
    report = read(d/"reload.json")
    updates = sum(s["verified_steps"] for s in report["verified"].values())
    assert updates == len(MODELS)*UPDATES
    put(d/"result.json", status(key, updates, seed=seed, coverage=coverage,
                                 models=trained, reload=report, plan=sha(pp), train_windows=len(idx)))


if __name__ == "__main__":
    assert __debug__ and os.environ["CUDA_VISIBLE_DEVICES"] == "" and torch.get_num_threads() == 1
    decision = read(SRC/"decision.json")
    assert decision["decision_id"] == "IROS-D004" and decision["allow_new_training"]
    assert list(SEEDS) == decision["force"]["seeds"] and not decision["formal_tests"]
    torch.use_deterministic_algorithms(True)
    key, directory = sys.argv[1], Path(sys.argv[2])
    if key == "--audit":
        audit(directory)
    else:
        assert directory == JOBS/key and not (directory/"result.json").exists()
        family, panel, stage, *rest = key.split("-")
        assert family == "force"
        if stage == "train":
            seed = int(rest[0])
            assert seed in SEEDS
            train(key, directory, panel, seed)
        else:
            from force_eval import evaluate, summary
            if stage == "summary":
                summary(key, directory, panel)
            else:
                assert stage == "eval" and int(rest[0]) in SEEDS
                evaluate(key, directory, panel, int(rest[0]))
