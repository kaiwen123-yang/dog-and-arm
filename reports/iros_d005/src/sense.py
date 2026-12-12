"""D005 simulation-only force inference. This API never receives a judge, scene or clock."""
from functools import lru_cache
import os
import numpy as np
import torch
from effort_dynamic import integrated
from effort_proxy import OFF, SCALE
from force_data import SRC, JOBS, read, sha
from force_run import SEEDS, predict, reload_model

# Frozen D004 mixed final checkpoints. Same model for all task directions and loads.
WEIGHTS = {
    "body5": {
        4101: "fe34ef7d99a120385270b6fef33b1ec1909fee5dca311b207bb56f4df0ed0d67",
        4102: "e1ab606433ae80aff9b98d2243c8ae48fb8969a970542cb7034f64de69d7a1be",
        4103: "1efcd3a6bc885178d1235bf6680994de573c71e5a010f91c978bac7d262134fd",
    },
    "body9": {
        4101: "dd7b55ad6109540d8f381f22ee65bd0ef7e5d799d457a6af0c14d89027e80608",
        4102: "dad721ddd3ed57afa802badd1e5cf7c46777da8833189e347b1923d3526a2f42",
        4103: "51cd6448f22ddc00109a95f2b88cec307deb103fde8072ffff20a062176618ab",
    },
}
HISTORY = {"analytic": 2, "body5": 5, "body9": 9}


@lru_cache(maxsize=6)
def frozen(name, seed):
    """Shared read-only weights, no per-controller history. Preserve ambient Torch RNG."""
    assert __debug__ and os.environ["CUDA_VISIBLE_DEVICES"] == "" and torch.get_num_threads() == 1
    key = f"force-mixed-train-{seed}"
    d = JOBS/key
    r = read(d/"result.json")
    receipt = read(JOBS.parent/"receipts"/(key+".json"))
    assert receipt["result_sha"] == sha(d/"result.json")
    assert receipt["issued_sha"] == sha(d/"issued.json")
    assert r["plan"] == sha(d/"force_plan.json") and r["seed"] == seed
    plan = read(d/"force_plan.json")
    assert plan["panel"] == "mixed" and all(sha(SRC/k)==v for k,v in plan["source"].items())
    checksum = WEIGHTS[name][seed]
    assert checksum == r["models"][name]["sha"] == r["reload"]["verified"][name]["sha"]
    with torch.random.fork_rng(devices=[]):
        net, z = reload_model(d/(name+".pt"), name, checksum, r["plan"])
    assert z["seed"] == seed and z["final"] == r["models"][name]["final"]
    net.requires_grad_(False)
    return net, {k: z[k] for k in ("name", "mean", "std")}


def _inputs(p, u):
    p, u = np.asarray(p, dtype=float), np.asarray(u, dtype=float)
    assert p.ndim == 2 and p.shape[1] == 52 and u.shape == (len(p),23)
    assert np.isfinite(p).all() and np.isfinite(u).all()
    return p, u


def _estimate(p, u, enabled):
    a, b = p[:-1], p[1:]
    return integrated(a[:,16:22], a[:,39:45], a[:,49:52],
                      b[:,16:22], b[:,39:45], b[:,49:52],
                      u[:-1,16:22], u[1:,16:22], enabled)[1]


def _features(p, u):
    err = p[:,16:22] - OFF - SCALE*u[:,16:22]
    return torch.from_numpy(np.concatenate((p[:,16:23], p[:,39:46], u[:,16:23], err,
                                             p[:,:12], p[:,23:39], p[:,46:52], u[:,:16]), 1).astype("f"))


class Sense:
    """At decision k, estimate the previous complete interval's body-frame force in N.

    Inputs are the 52 current proprioceptive values, 23 previous applied targets and
    whether the previous command was interpolated. No partial-window zero filling.
    prime() receives history strictly BEFORE the next call to update().
    """
    def __init__(self, method="analytic", seed=4101):
        assert method in HISTORY and seed in (*SEEDS, "mean")
        self.method = method
        self.seed = seed
        self.h = HISTORY[method]
        seeds = SEEDS if seed == "mean" else (seed,)
        self.weights = () if method=="analytic" else tuple(frozen(method, s) for s in seeds)
        self.p = np.zeros((self.h,52))
        self.u = np.zeros((self.h,23))
        self.reset()

    def reset(self):
        self.n = 0
        self.p.fill(0.)
        self.u.fill(0.)
        return self

    def prime(self, P, U):
        self.reset()
        assert len(P) == len(U)
        if len(P):
            p, u = _inputs(P[1-self.h:], U[1-self.h:])
            self.n = len(p)
            self.p[-self.n:] = p
            self.u[-self.n:] = u
        return self

    @torch.inference_mode()
    def _infer(self, p, u, f):
        if not self.weights:
            return f
        data = dict(x=_features(p,u), f=torch.from_numpy(f.astype("f")))
        idx = torch.arange(self.h-1, len(p))
        for part in idx.split(512):
            ys = [predict(net, data, part, z).numpy().astype(float) for net,z in self.weights]
            f[part.numpy()] = ys[0] if len(ys)==1 else np.mean(ys, axis=0)
        return f

    def update(self, p, prev, interp_prev):
        p, prev = np.asarray(p), np.asarray(prev)
        assert p.shape == (52,) and prev.shape == (23,)
        assert np.isfinite(p).all() and np.isfinite(prev).all() and interp_prev in (0,1)
        self.p[:-1] = self.p[1:]
        self.u[:-1] = self.u[1:]
        self.p[-1], self.u[-1] = p, prev
        self.n = min(self.h, self.n+1)
        if self.n < self.h:
            return None
        f = np.zeros((self.h,3))
        f[-1] = _estimate(self.p[-2:], self.u[-2:], np.array([bool(interp_prev)]))[0]
        result = self._infer(self.p, self.u, f)[-1].copy()
        assert np.isfinite(result).all()
        return result

    def batch(self, P, U, interp_prev):
        """Vectorized causal replay. Does not change online state. Invalid warm-up rows are NaN."""
        p, u = _inputs(P,U)
        flags = np.asarray(interp_prev)
        assert flags.shape == (len(p),) and np.isin(flags, [0,1]).all()
        f = np.full((len(p),3), np.nan)
        if len(p) >= self.h:
            f[1:] = _estimate(p, u, flags[1:].astype(bool))
            f = self._infer(p,u,f)
            assert np.isfinite(f[self.h-1:]).all()
            f[:self.h-1] = np.nan
        return f
