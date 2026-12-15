"""COORD offline regression only. No physics, action selection, or network."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone, timedelta
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import platform
import sys

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
          "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.dont_write_bytecode = True
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.use_deterministic_algorithms(True)
SEEDS = (3, 7, 11)
KINDS = ("mlp", "gru")
STEPS, BATCH = 360, 64
HIST, HORIZON = 12, 5
sha = lambda b: hashlib.sha256(b).hexdigest()
source = lambda: sha(Path(__file__).read_bytes())
now = lambda: datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")
read = lambda p: json.loads(p.read_bytes())
FIT = "5e7c9382632c061b750e597a947e84ef8fa08d7f7024ad59cf17aec01186a661"
MATRIX = "f66fbec5810dfec8cdd40683814b6243891eb608684c5596e28216b0ae41f283"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def save(p, data):
    tmp = p.with_suffix(".part")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(p)


def paths(root):
    return ((root / "delivery", root / "snapshots") if (root / "delivery").is_dir()
            else (root / "run", root / "traces"))


def load_rows(root):
    files, _ = paths(root)
    f = files / "fitdata.json"
    require(sha(f.read_bytes()) == FIT, "wrong fit data")
    records = read(f)["rows"]
    require(len(records) == 24 and {(r["env"], r["profile"]) for r in records} ==
            {(i, p) for i in range(20, 28) for p in ("quiet", "assist", "release")}, "split")
    return sorted(records, key=lambda r: r["id"])


def trace(root, r):
    _, folder = paths(root)
    require(r["group"] == "fitdata" and r["law"] == "p6" and r["task"] == "push25", "group")
    with np.load(folder / (r["id"] + ".npz"), allow_pickle=False) as f:
        x, d = f["x"], f["door"]
    require(sha(x.tobytes()+d.tobytes()) == r["trace_sha"], "trace hash")
    require(x.shape == (r["obs_count"], 75) and np.all(np.isfinite(x)) and
            np.all(np.diff(x[:, 0]) == 10) and np.array_equal(d[:, 0], np.arange(len(d))),
            "time base")
    return x, d


def features(x):
    # Absolute decision index is deliberately excluded, as are feedback logs and labels.
    idx = np.arange(HIST-1, len(x))
    return x[:, 1:49][idx[:, None] - np.arange(HIST-1, -1, -1)]


def dataset(root, training):
    windows, targets, metadata = [], [], []
    for r in load_rows(root):
        if (r["env"] < 26) != training:
            continue
        x, d = trace(root, r)
        z = features(x)
        idx = np.arange(HIST-1, len(x))
        # Mean ground truth from the ten completed substeps, used as supervision only.
        truth = x[:, 72:75]
        valid = idx + HORIZON < len(x)
        future = np.minimum(idx + HORIZON, len(x)-1)
        require(np.all(x[future[valid], 0] - x[idx[valid], 0] == 50), "horizon")
        windows.append(z)
        targets.append(np.c_[truth[idx], truth[future] - truth[idx], valid.astype("f")])
        if not training:
            offset = x[idx, 0].astype(int) - r["opening"]
            env = r["case"]["env"]
            # Turning labels, event times and failure status are never estimator inputs.
            quiet = r["profile"] == "quiet"
            for tick in offset:
                metadata.append((r["env"], r["profile"], int(tick),
                                 env["onset"] if not quiet else -10000,
                                 r["off_tick"] if not quiet else -10000,
                                 env["ramp"], r["steps"]-r["opening"] if r["failure"] else -10000))
    return torch.from_numpy(np.concatenate(windows)), torch.from_numpy(np.concatenate(targets)), metadata


def preflight(root):
    files, _ = paths(root)
    require(sha((files/"matrix.json").read_bytes()) == MATRIX, "matrix changed")
    matrix = read(files/"matrix.json")
    tests = {j["env"]["slot"] for batch in matrix["jobs"].values() for j in batch}
    require(tests.isdisjoint(range(20, 28)), "root overlap")
    receipts = [read(p) for p in (root/"receipts").glob("*.json")
                if p.name.split("-")[0] in matrix["jobs"]]
    require(len(receipts) == 684, "missing evaluation records")
    q0 = [set(), set(), {r["initial"] for r in receipts}]
    windows = [set(), set()]
    rows = []
    for r in load_rows(root):
        x, d = trace(root, r)
        z = features(x)
        split = int(r["env"] >= 26)
        q0[split].add(r["initial"])
        windows[split].update(sha(a.tobytes()) for a in z)
        masked = x.copy()
        masked[:, 0] = np.nan
        masked[:, 49:] = np.nan
        require(np.array_equal(features(masked), z), "forbidden channel")
        cut = len(x)//2
        masked[cut+1:, 1:49] = np.nan
        require(np.array_equal(features(masked)[:cut-HIST+2], z[:cut-HIST+2]), "future feature")
        rows.append(dict(id=r["id"], root=r["env"], trace_sha=r["trace_sha"],
                         initial=r["initial"], split=("train", "validation")[split],
                         windows=len(z), future=len(z)-HORIZON, failure=r["failure"],
                         extra_delay_ms=20*r["case"]["env"]["delay"],
                         peak_net_N=float(d[:, 3].max()), peak_gap_mm=float(d[:, 4].max())))
    require(not (windows[0] & windows[1]), "duplicate histories between splits")
    require(not (q0[0] & q0[1] or q0[0] & q0[2] or q0[1] & q0[2]), "initial state overlap")
    return dict(time=now(), source=source(), fitdata_sha=FIT, matrix_sha=MATRIX,
                python=platform.python_version(), numpy=np.__version__, torch=torch.__version__,
                seeds=SEEDS, steps=STEPS, batch=BATCH, train_roots=list(range(20,26)),
                validation_roots=[26,27], matrix_roots=sorted(tests), matrix_rows=len(receipts),
                distinct_initial_qpos=[len(k) for k in q0], no_shared_initial_qpos=True,
                distinct_input_histories=[len(k) for k in windows], no_shared_histories=True,
                forbidden_channels_and_future_poison_tests="passed", rows=rows)


class Model(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        if kind == "mlp":
            self.body = nn.Sequential(nn.Flatten(), nn.Linear(576,21), nn.GELU(),
                                      nn.Linear(21,20), nn.GELU())
            self.head = nn.Linear(20,6)
        else:
            require(kind == "gru", "model")
            self.body = nn.GRU(48,44,batch_first=True)
            self.head = nn.Linear(44,6)

    def forward(self, x):
        z = self.body(x)
        if self.kind == "gru":
            z = z[1][-1]
        return self.head(z)


def split_masks(rows):
    root, profile, tick, onset, off, ramp, fail = zip(*rows)
    t, a, b, h, f = map(np.array, (tick, onset, off, ramp, fail))
    masks = {"all": np.ones(len(t), dtype=bool),
             "root26": np.array(root)==26, "root27": np.array(root)==27,
             "onset_next100ms": (t <= a) & (a < t+50),
             "ramp": (t >= a) & (t < a+h),
             "off_next100ms": (t <= b) & (b < t+50),
             "after_off_200ms": (t > b) & (t <= b+100),
             "last_200ms_before_failure": (f > t) & (f <= t+100)}
    for i in (26,27):
        for p in ("quiet","assist","release"):
            masks[str(i)+"_"+p] = (np.array(root)==i) & (np.array(profile)==p)
    return masks


def scores(force, change, y, meta):
    out = {}
    for label, mask in split_masks(meta).items():
        ok = torch.from_numpy(mask)
        good = ok & y[:,6].bool()
        def rmse(e):
            if not len(e):
                return None
            return float(e.double().square().sum(-1).mean().sqrt())
        out[label] = dict(n=int(ok.sum()), valid_future=int(good.sum()),
                          current_N=rmse((force-y[:,:3])[ok]),
                          change_N=rmse((change-y[:,3:6])[good]),
                          future_N=rmse((force+change-y[:,:3]-y[:,3:6])[good]))
    return out


def evaluate(kind, checkpoint, inputs, labels, meta):
    model = Model(kind)
    c = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(c["model"])
    model.eval()
    with torch.inference_mode():
        x = ((inputs-c["mu"])/c["sd"]).clamp(-8,8)
        z = torch.cat([model(b) for b in x.split(128)])
        pred = inputs[:,-1,39:42] + z[:,:3].clamp(-1,1)
        return scores(pred, z[:,3:], labels, meta)


def train(job):
    root, folder, kind, seed = job
    name = f"{kind}-{seed}"
    path = folder/(name + ".pt")
    summary = folder/(name + ".json")
    if summary.exists():
        r = read(summary)
        require(r["source"] == source() and r["checkpoint_sha"] == digest(path), "resume identity")
        return r
    start = now()
    x,y,_ = dataset(root, True)
    mu = x[:,-1].mean(0)
    sd = x[:,-1].std(0).clamp_min(.005)
    dyn = x[:,-1,39:42]
    x = ((x-mu)/sd).clamp(-8,8)
    require(len(x) == 14870 and int(y[:,6].sum()) == 14780, "train count")
    torch.manual_seed(seed)
    model = Model(kind)
    opt = torch.optim.AdamW(model.parameters(), lr=.0015, weight_decay=.005)
    stream = torch.Generator().manual_seed(seed+1215000)
    ids = torch.randint(len(x), (STEPS,BATCH), generator=stream)
    curve = []
    for step,i in enumerate(ids, 1):
        z = model(x[i])
        cur = F.smooth_l1_loss(z[:,:3], y[i,:3]-dyn[i], beta=.12)
        raw = F.smooth_l1_loss(z[:,3:], y[i,3:6], beta=.2, reduction="none")
        nxt = (raw*y[i,6:]).mean()
        loss = cur + .22*nxt
        require(torch.isfinite(loss).item(), "nonfinite loss")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        opt.step()
        curve.append([step, float(cur.detach()), float(nxt.detach()), float(loss.detach())])
    tmp = path.with_suffix(".partial")
    torch.save(dict(mu=mu,sd=sd,model=model.state_dict(),kind=kind,seed=seed), tmp)
    tmp.replace(path)
    v,w,meta = dataset(root, False)
    require(len(v) == 3344 and int(w[:,6].sum()) == 3314, "validation count")
    metrics = evaluate(kind, path, v, w, meta)
    result = dict(start=start, end=now(), name=name, source=source(), checkpoint_sha=digest(path),
                  minibatches_sha=sha(ids.numpy().tobytes()), parameters=sum(p.numel() for p in model.parameters()),
                  curve_columns=["update","current_huber","masked_change_huber","total"],
                  curve=curve, validation=metrics)
    save(summary, result)
    print(now(),name,metrics["all"],flush=True)
    return result


def digest(p):
    return sha(p.read_bytes())


def main(args):
    folder = args.out.resolve()
    root = args.evidence.resolve()
    info = preflight(root)
    v,w,meta = dataset(root, False)
    results = {name: scores(v[:,-1,sl],torch.zeros_like(w[:,:3]),w,meta)
               for name,sl in (("proxy",slice(36,39)),("dynamics",slice(39,42)))}
    jobs = [(root,folder,k,s) for s in SEEDS for k in KINDS]
    if args.verify:
        prev = read(folder/"manifest.json")
        require(all(info[k] == prev[k] for k in info if k!="time"), "manifest")
        for _,_,k,s in jobs:
            p = folder/f"{k}-{s}.pt"
            r = read(p.with_suffix(".json"))
            stats = evaluate(k,p,v,w,meta)
            require(r["checkpoint_sha"] == digest(p) and stats == r["validation"], r["name"])
            results[r["name"]] = stats
        require(results == read(folder/"complete.json")["metrics"], "analytical or network scores")
        print("Verified 24 source traces, both analytical references and all six reloaded checkpoints.")
        return
    import fcntl
    folder.mkdir(exist_ok=True)
    with (folder/".writer.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX|fcntl.LOCK_NB)
        manifest = folder/"manifest.json"
        if manifest.exists():
            prev = read(manifest)
            require(all(info[k] == prev[k] for k in info if k!="time"), "manifest drift")
        else:
            save(manifest,info)
        print(now(),"preflight passed",info["distinct_initial_qpos"],flush=True)
        with ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context("spawn")) as pool:
            rows = list(pool.map(train, jobs))
        for i in range(0,len(rows),2):
            require(rows[i]["minibatches_sha"] == rows[i+1]["minibatches_sha"], "paired batches")
        for item in rows:
            results[item["name"]] = item["validation"]
        save(folder/"complete.json",dict(completed=now(), source=source(), metrics=results))
        print(now(),"completed",len(rows),"models",flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--evidence", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--verify", action="store_true")
    main(p.parse_args())
