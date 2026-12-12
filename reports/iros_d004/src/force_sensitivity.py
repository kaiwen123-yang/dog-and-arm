"""D004 post hoc sensitivity checks, read only. Run after src/env.sh, with argument nominal or mixed."""
from collections import Counter, defaultdict
import hashlib
import json
import os
import sys
import numpy as np
import torch

from force_data import HMAX, JOBS, SRC, dataset, manifest, read, sha
from force_run import BATCH, MODELS, SEEDS, UPDATES, parents, predict, reload_model
from force_eval import metrics, norm
from force_panels import PANELS


def digest(*items):
    h = hashlib.sha256()
    for a in items:
        h.update(np.ascontiguousarray(a, dtype="<f8").tobytes())
    return h.hexdigest()


def checked(key):
    d = JOBS/key
    receipt = read(JOBS.parent/"receipts"/(key+".json"))
    assert sha(d/"issued.json") == receipt["issued_sha"]
    assert sha(d/"result.json") == receipt["result_sha"]
    return read(d/"result.json")


def inspect_source(r):
    # Omit side, goal, method, random seeds and labels from physical keys.
    d = JOBS/r["key"]
    assert checked(r["key"])["trace"] == r["trace"]
    scene = read(d/"domain_plan.json")["scenes"][r["design_root"]]
    perturb = [scene["perturbation"][a] for a in ("dx", "dy", "yaw")]
    with np.load(d/"trace.npz", allow_pickle=False) as f:
        q, v, s, u = [f[k] for k in ("qpos", "qvel", "sensor", "applied")]
    prefixes = {}
    for length in (1, 9, 17, 100):
        if len(s) >= length:
            prefixes[f"physical_{length}"] = digest(q[:length], v[:length])
            prefixes[f"public_{length}"] = digest(s[:length, :75])
            if length > 1:
                prefixes[f"motion_{length}"] = digest(q[:length], v[:length], u[:length-1])
    return dict(key=r["key"], root=r["root"], split=r["split"], trace=r["trace"],
                perturbation=digest(perturb), initial_state=digest(q[0], v[0]),
                physical_parent=digest(q[0], v[0], perturb), **prefixes)


def check_split(train, dev):
    assert train[0]["partition"] == dev[0]["partition"]
    a, b = ([inspect_source(r) for r in rows] for rows in (train, dev))
    stats = {}
    for field in sorted(set(a[0]) - {"key", "split"}):
        left = {r[field] for r in a if field in r}
        right = {r[field] for r in b if field in r}
        stats[field] = dict(train_unique=len(left), dev_unique=len(right),
                            cross_collisions=len(left & right))
        if not field.startswith("public_"):
            assert left.isdisjoint(right), (field, left & right)
    for field in ("initial_state", "perturbation", "physical_parent", "root"):
        for group in (a, b):
            by_root = defaultdict(set)
            for row in group:
                by_root[row["root"]].add(row[field])
            assert all(len(z) == 1 for z in by_root.values())
            assert len({z[field] for z in group}) == len(by_root)
    return dict(stats=stats, sources=a+b)


def sampler(train):
    roots, windows, hashes = [], [], []
    for row in train:
        n = max(0, row["decisions"]-HMAX+1)
        roots.extend([row["root"]]*n)
        windows.extend([row["key"]]*n)
        with np.load(JOBS/row["key"]/"trace.npz", allow_pickle=False) as f:
            s = np.ascontiguousarray(f["sensor"][:, :75], dtype="<f8")
        for i in range(n):
            hashes.append(hashlib.sha256(s[i:i+HMAX].tobytes()).digest())
    n = len(windows)
    report = dict(n=n, h17_public_distinct=len(set(hashes)), eligible_by_root=dict(Counter(roots)),
                  eligible_by_trace=dict(Counter(windows)), seeds={})
    final = {}
    for seed in SEEDS:
        rng = torch.Generator().manual_seed(seed)
        ix = torch.cat([torch.randint(n, (BATCH,), generator=rng) for _ in range(UPDATES)]).tolist()
        distinct = len(set(ix))
        report["seeds"][str(seed)] = dict(draws=len(ix), unique=distinct, repeated=len(ix)-distinct,
                                         unique_h17_public=len({hashes[i] for i in ix}),
                                         by_root=dict(Counter(roots[i] for i in ix)),
                                         by_trace=dict(Counter(windows[i] for i in ix)))
        final[seed] = rng.get_state()
    return report, final


def public_overlap(train, dev, masks):
    # Hash the actual neural input columns before scaling (wheel angle is omitted).
    # Include the past interpolation flag governing the current analytical skip.
    # Derived tracking error is a deterministic function of these same columns.
    def tokens(rows):
        for row in rows:
            with np.load(JOBS/row["key"]/"trace.npz", allow_pickle=False) as f:
                a = f["sensor"].astype(float)
                s = np.ascontiguousarray(np.c_[a[:, :12], a[:, 16:75]], dtype="<f8")
                interp = np.maximum.accumulate(f["control"][:, 3] >= 4)
            for k in range(HMAX-1, len(s)):
                yield [hashlib.sha256(s[k+1-h:k+1].tobytes()+bytes([int(interp[k-1])])).digest()
                       for h in (9, 17)]
    train_sets = [set(), set()]
    for hashes in tokens(train):
        for seen, value in zip(train_sets, hashes):
            seen.add(value)
    hits = np.asarray([[value in seen for value,seen in zip(hashes,train_sets)]
                       for hashes in tokens(dev)], dtype=bool)
    overlap = {}
    for j, h in enumerate((9, 17)):
        mask = hits[:, j]
        overlap[str(h)] = dict(total=int(mask.sum()), dev=len(mask), train_distinct=len(train_sets[j]),
                               by_group={k:int((mask&masks[k]).sum()) for k in
                                         ("moving", "stopped", "loaded", "common_moving", "common_stopped")})
        for group in ("moving", "stopped", "loaded", "common_moving"):
            masks[f"novel{h}_{group}"] = masks[group] & ~mask
    return overlap


def groups(rows, meta):
    masks, counts = defaultdict(list), []
    for row, (m, common) in zip(rows, meta):
        assert row["key"] == m["key"]
        if not m["windows"]:
            counts.append(dict(key=row["key"], windows=0))
            continue
        with np.load(JOBS/row["key"]/"trace.npz", allow_pickle=False) as f:
            u, v, g = f["applied"], f["qvel"], f["signals"]
        k = np.arange(HMAX-1, len(u))
        f = g[:(len(u)-1)*10].reshape(-1, 10, 26)
        sw = m["sw"] if m["sw"] is not None else len(u)

        def past16(mask):
            return np.convolve(mask.all(1).astype(int), np.ones(16), "full")[k-1] == 16

        free = past16(np.isin(f[:, :, 0], [0, 1]) & (f[:, :, 1] < 1e-7)) & (k < sw)
        loaded = past16(np.isin(f[:, :, 0], [4, 5])) & (k >= sw + 16)
        speed = norm(v[k, :2])
        moving = free & (speed > .05)
        stopped = free & (speed < .005)
        active = (np.abs(u[k-1, :2]) > 1e-7).any(1)
        assert not (loaded & ~common["loaded"]).any()
        assert not (moving & ~common["moving"]).any()
        assert not (stopped & ~common["stopped"]).any()
        strong_loaded = loaded & common["net_gt_05"]
        selections = dict(moving=moving, stopped=stopped, loaded=loaded,
                          common_moving=common["moving"], common_stopped=common["stopped"])
        for tag, mask in selections.items():
            masks[tag].append(mask)
        counts.append(dict(key=row["key"], windows=len(k), omitted_start_ticks=HMAX-1,
                           unobserved_tail_ms=int(len(g)-10*k[-1])*2, strict_loaded=int(loaded.sum()),
                           loaded_and_gt05=int(strong_loaded.sum()),
                           loaded_active=int((loaded & active).sum()),
                           loaded_gt05_active=int((strong_loaded & active).sum()),
                           loaded_gt05_active_gt5mm_s=int((strong_loaded & active & (speed>.005)).sum()),
                           loaded_gt05_active_gt50mm_s=int((strong_loaded & active & (speed>.05)).sum())))
    return {k:np.concatenate(v) for k,v in masks.items()}, counts


def report(y, pred, masks, meta):
    by_group = {}
    for tag, m in masks.items():
        scores = metrics(pred[m], y[m])
        by_group[tag] = scores
        pos = 0
        by_root, by_trace = defaultdict(list), {}
        counts = Counter()
        for rec, _ in meta:
            stop = pos + rec["windows"]
            idx = np.flatnonzero(m[pos:stop]) + pos
            if len(idx):
                by_root[rec["root"]].extend(idx)
                by_trace[rec["key"]] = float(norm(pred[idx]-y[idx]).mean())
            if not tag.endswith("loaded"):
                mag = norm(pred[pos:stop])
                for thresh, name in ((.5, "clusters05"), (1., "clusters1")):
                    flag = m[pos:stop] & (mag > thresh)
                    counts[name] += int(np.sum(np.diff(np.r_[False, flag].astype(int)) == 1))
            pos = stop
        assert pos == len(y)
        root_means = {root:float(norm(pred[ii]-y[ii]).mean()) for root, ii in by_root.items()}
        scores.update(**counts, root_vector_mean_N=root_means,
                      equal_root_N=float(np.mean(list(root_means.values()))) if root_means else None,
                      equal_trace_N=float(np.mean(list(by_trace.values()))) if by_trace else None)
    return by_group


def models(source, train, x, idx, states=None):
    for seed in SEEDS:
        key = f"force-{source}-train-{seed}"
        r = checked(key)
        t = JOBS/key
        plan = read(t/"force_plan.json")
        assert r["plan"] == sha(t/"force_plan.json") and r["seed"] == seed
        assert plan["parents"] == train and r["training_updates"] == UPDATES*len(MODELS)
        assert all(sha(SRC/name)==h for name,h in plan["source"].items())
        for name in MODELS:
            expected = r["models"][name]["sha"]
            assert r["reload"]["verified"][name]["sha"] == expected
            model, z = reload_model(t/(name+".pt"), name, expected, r["plan"])
            assert z["seed"] == seed and z["final"] == r["models"][name]["final"]
            if states is not None:
                assert torch.equal(z["rng"], states[seed])
            p = torch.cat([predict(model, x, batch, z) for batch in idx.split(512)])
            assert torch.isfinite(p).all()
            yield seed, name, expected, p.numpy().astype(float)


@torch.no_grad()
def sensitivity(panel):
    assert panel in (*PANELS, "nominal")
    source = "nominal" if panel == "reference" else panel
    train = manifest(parents(source, "train"), "train")
    dev = manifest(parents(panel, "dev"), "dev")
    split = check_split(train, dev)
    sampled, states = sampler(train)
    x, y, idx, meta = dataset(dev)
    truth = y.numpy().astype(float)
    masks, counts = groups(dev, meta)
    overlap = public_overlap(train, dev, masks)
    scores = dict(analytic=report(truth, x["f"][idx].numpy().astype(float), masks, meta))
    checkpoints = {}
    for seed, name, expected, pred in models(source, train, x, idx, states):
        checkpoints[f"{name}_{seed}"] = expected
        scores[f"{name}_{seed}"] = report(truth, pred, masks, meta)
    worst = {name: {tag: max(v) if (v:=[scores[f"{name}_{s}"][tag]["equal_root_N"] for s in SEEDS
                                         if scores[f"{name}_{s}"][tag]["n"]]) else None
                    for tag in masks} for name in MODELS}
    return dict(panel=panel, split=split, train_sampling=sampled, dev=counts, scores=scores,
                body_history_overlap=overlap,
                worst_seed_equal_root_N=worst, physics_steps=0, training_updates=0, checkpoints=checkpoints,
                note="Post hoc diagnostics. Strict groups require 16 complete 20 ms intervals. common_* uses the original eight intervals. Clusters are contiguous flagged samples within each trace. Active means a preceding applied high-level base component exceeded 1e-7. Public channel prefix overlap alone need not imply a common physical root.")


if __name__ == "__main__":
    assert __debug__ and not os.environ["CUDA_VISIBLE_DEVICES"] and torch.get_num_threads()==1
    print(json.dumps(sensitivity(sys.argv[1]), allow_nan=False, sort_keys=True))
