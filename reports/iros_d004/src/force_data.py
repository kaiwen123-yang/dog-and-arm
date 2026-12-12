"""D004 50 Hz pre-decision features and separately constructed retrospective labels."""
from pathlib import Path
import hashlib
import json
import os

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from effort_dynamic import integrated
from effort_proxy import OFF, SCALE

SRC = Path(__file__).resolve().parent
JOBS = Path(os.environ["R"]) / "jobs"
TASKS = ("pull15", "pull25", "push15", "push25")
HMAX = 17


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def manifest(names, split):
    """Authenticate all roots before extracting any windows. Never glob for data."""
    assert split in ("train", "dev", "calibration", "shift_dev")
    dec = read(SRC/"decision.json")
    out, registry = [], None
    for name in names:
        d = JOBS/name
        r = read(d/"result.json")
        plan = read(d/"domain_plan.json")
        assert r["key"] == name and r["source"] == "D004/native/K"
        assert plan["source"] == dec["source_commit"] and plan["csv_sha"] == dec["domain"]["csv_sha256"]
        assert r["trace"] == sha(d/"trace.npz") and r["plan"] == sha(d/"domain_plan.json")
        assert r["split"] == plan["split"] == split and r["partition"] == plan["partition"]
        assert r["hidden_invariance"] == r["decisions"] and not r["oracle"]
        p = plan["partitions"]
        assert len(p) == len(set(p.values())) == 80
        assert registry is None or registry == p
        registry = p
        tag = r["design_root"]
        assert tag.rsplit("_", 2)[:2] == [split, r["task"]]
        assert r["root"] == p[tag] == plan["root"] and r["job"]["scene"] == tag
        assert name == "domain-" + tag.replace("_", "-") + "-" + r["variant"] or (
            name == "domain-" + "-".join(tag.rsplit("_", 2)) + "-" + r["variant"])
        out.append({k: r[k] for k in ("key", "task", "split", "root", "design_root", "partition",
                                       "trace", "plan", "full", "steps", "decisions", "sw", "failure",
                                       "variant")} | {"receipt": sha(d/"result.json"), "load": r["job"]["load"]})
    assert len({r["trace"] for r in out}) == len(out) > 0
    assert len({r["partition"] for r in out}) == 1
    return out


def onboard(p, prev, cursor, template, task):
    """No judge or simulator states. The command task is used only in the clock arm."""
    assert p.shape[1] == 52 and prev.shape == (len(p), 23)
    a, b = p[:-1], p[1:]
    # Template 4 starts servo interpolation. Use only the preceding intervals.
    enabled = np.maximum.accumulate(template[:-1] >= 4)

    def analytical(gyro):
        return integrated(a[:, 16:22], a[:, 39:45], gyro[:-1],
                          b[:, 16:22], b[:, 39:45], gyro[1:],
                          prev[:-1, 16:22], prev[1:, 16:22], enabled)[1]

    f = analytical(p[:, 49:52])
    arm_f = analytical(np.zeros_like(p[:, 49:52]))
    tracking = p[:, 16:22] - OFF - SCALE * prev[:, 16:22]
    arm = np.c_[p[:, 16:23], p[:, 39:46], prev[:, 16:23], tracking]
    body = np.c_[p[:, :12], p[:, 23:39], p[:, 46:52], prev[:, :16]]
    goal = np.eye(4)[np.full(len(p), TASKS.index(task))]
    clock = np.c_[np.arange(len(p)) * .02, cursor, template, goal]
    return dict(x=np.c_[arm, body], arm=arm, clock=clock, f=np.vstack(([0.]*3, f)),
                arm_f=np.vstack(([0.]*3, arm_f)))


def score_only(q, v, g, k, sw):
    """Previous complete interval, net force on robot averaged in world axes first."""
    g10 = g[:k[-1]*10].reshape(-1, 10, 26)
    axes = Rotation.from_quat(np.roll(q[k-1, 3:7], -1, axis=1)).as_matrix()
    truth = (axes.transpose(0, 2, 1) @ g10[k-1, :, 14:17].mean(1)[..., None])[..., 0]

    def past8(mask):
        return np.convolve(mask.all(1).astype(int), np.ones(8), "full")[k-1] == 8
    free = past8(np.isin(g10[:, :, 0], [0, 1]) & (g10[:, :, 1] < 1e-7)) & (k < sw)
    speed = np.linalg.norm(v[k, :2], axis=1)
    masks = dict(all=np.ones(len(k), bool), moving=free & (speed > .05),
                 stopped=free & (speed < .005),
                 loaded=past8(np.isin(g10[:, :, 0], [4, 5])) & (k >= sw+8),
                 both=(g10[k-1, :, 6] > 0).all(1),
                 net_gt_05=np.linalg.norm(truth, axis=1) > .5)
    return truth, masks


def dataset(rows):
    feats, targets, meta, indices = [], [], [], []
    offset = 0
    for r in rows:
        path = JOBS/r["key"]/"trace.npz"
        assert sha(path) == r["trace"]
        with np.load(path, allow_pickle=False) as data:
            s = data["sensor"].astype(float)
            u, c = data["applied"], data["control"]
            q, v, g = data["qpos"], data["qvel"], data["signals"]
        n = len(s)
        assert n == r["decisions"] == len(u) == len(c)
        assert (n-1)*10 < len(g) == r["steps"] <= n*10
        assert np.array_equal(c[:, 0], np.arange(n))
        assert np.allclose(s[:, -2], .02*np.arange(n), rtol=0, atol=1e-5)
        assert np.array_equal(s[1:, 68:75], u[:-1, 2:])
        assert np.array_equal(c[:, -9:].astype("f"), u.astype("f"))
        sw = r["sw"] if r["sw"] is not None else n
        assert np.array_equal(np.maximum.accumulate(c[:, 3] >= 4), np.arange(n) >= sw)
        k = np.arange(HMAX-1, n)
        base = dict(**r, peak_2ms_N=float(g[:, 1].max()), windows=len(k))
        if not len(k):
            meta.append((base, {}))
            continue
        def prefix(end):
            return onboard(s[:end, :52], s[:end, 52:75], c[:end, 2], c[:end, 3], r["task"])
        x = prefix(n)
        for cut in {HMAX, min(sw+5, n), max(HMAX, n//2)}:
            if 2 <= cut <= n:
                for key, val in prefix(cut).items():
                    assert np.allclose(val, x[key][:cut], atol=1e-8, rtol=1e-8)
        target, masks = score_only(q, v, g, k, sw)
        feats.append(x)
        targets.append(target)
        indices.append(k+offset)
        meta.append((base, masks))
        offset += n
    if not feats:
        return {}, None, None, meta
    inputs = {key: torch.from_numpy(np.vstack([x[key] for x in feats]).astype("f"))
              for key in feats[0]}
    y = torch.from_numpy(np.vstack(targets).astype("f"))
    assert all(torch.isfinite(t).all() for t in (*inputs.values(), y))
    return inputs, y, torch.from_numpy(np.concatenate(indices).astype("int64")), meta
