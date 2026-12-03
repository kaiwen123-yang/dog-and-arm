"""Immutable identities and native MM07 paths shared by all stages on D54."""
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
from scripts.multimodal.mm05_common import digest, read, signature, write

ROOT = Path("/root/autodl-tmp/mm07-20261203")
OLD = ROOT.parent / "mm06-obs-20261203"
REPO = Path(__file__).resolve().parents[2]
REG_PATH = REPO / "results/planning/multimodal_mm07_20261203/registration.json"
REG = read(REG_PATH)
TASKS = (("pull", 15), ("pull", 25), ("push", 15), ("push", 25))
ABI = "mm07-precision-v1"
PYTHON = "/root/autodl-tmp/.mm04-py312/bin/python"
FROZEN = read(OLD / "F/frozen.json")
FAMILY_SCALE = np.array([.07, .08] + [1.] * 7, dtype=np.float32)

def now():
    return datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds")

def locked_json(path, value):
    if path.exists():
        if read(path) != json.loads(json.dumps(value, default=lambda x:x.tolist())):
            raise RuntimeError(f"Immutable identity changed at {path}")
    else:
        write(path, value)

def draw(split, index):
    root = REG["split_rng_roots"][split]
    pose, appearance, physics = [np.random.default_rng(s) for s in np.random.SeedSequence([root, index]).spawn(3)]
    side, goal = TASKS[index % 4]
    dx,dy=pose.uniform(-.04,.04,2)
    return dict(id=f"MM07-{split}-{index:06d}",scene="tr_nominal",split=split,draw_index=index,
                side=side,goal=goal,perturbation=dict(dx=float(dx),dy=float(dy),yaw=float(pose.uniform(-4,4))),
                panel_rgb=appearance.uniform(.25,.85,3).tolist(),floor_rgb=appearance.uniform(.55,.82,3).tolist(),
                floor_seed=int(appearance.integers(2**31)),light=float(appearance.uniform(.87,1.13)),
                physics_stream=int(physics.integers(2**31)),physics_recipe="nominal",look="look0",size=128,
                role="teacher",method="P6-high/actual-local-v1")

def lock_splits():
    # Distinct offsets reserve independent teacher entrances within each panel.
    panels = {}
    for split, n in (("development",128),("confirmation",128),("final_test",100),("calibration",384)):
        rows = [draw(split,i) for i in range(n)]
        if split in ("development","confirmation"):
            rows += [draw(split,10000+i) for i in range(n)]
        path=ROOT/"splits"/f"{split}.json"
        locked_json(path,rows)
        panels[split]=dict(path=str(path),sha256=digest(path),n=len(rows))
    locked_json(ROOT/"splits/lock.json",dict(rng=REG["split_rng_roots"],generator_sha256=digest(Path(__file__)),panels=panels,
                  train_identity="SeedSequence([202612030701, immutable draw index]); four interleaved tasks; three independent children"))

def sha_columns(arrays):
    h=hashlib.sha256()
    for a in arrays:
        v=np.ascontiguousarray(a)
        h.update(str(v.dtype).encode()); h.update(str(v.shape).encode()); h.update(memoryview(v).cast("B"))
    return h.hexdigest()
