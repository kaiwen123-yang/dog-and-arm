"""MM05 identities, paid boundaries and native transition semantics."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np

ROOT = Path("/root/autodl-tmp/mm05-20261202")
PREV = Path("/root/autodl-tmp/mm04-20261201")
LEGACY = Path("/root/autodl-tmp/mm03-20261126")
REPO = Path(__file__).resolve().parents[2]
REG = REPO / "results/planning/multimodal_mm05_20261202/registration.json"
SEEDS = (1701, 1702, 1703)
TASKS = (("pull",15), ("pull",25), ("push",15), ("push",25))
TRAIN = ("tr_nominal","tr_load","tr_offset")
DEV = ("tr_nominal","va_pose")
PUBLIC = DEV + ("te_combination","te_mm02_combo_a","te_mm02_combo_b")
SCALE = np.array([.07,.08]+[1.]*7,np.float32)
PROTOCOL = "MM05-fp32-padded16-exposure100ms-causal20ms-v1"
GAMMA = .99


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def signature(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.part")
    def convert(v):
        if isinstance(v,Path): return str(v)
        if isinstance(v,np.ndarray): return v.tolist()
        if isinstance(v,np.generic): return v.item()
        raise TypeError(type(v))
    tmp.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False,default=convert)+"\n")
    tmp.replace(path)


def identity(high,low,kind):
    return dict(high=str(high),low=str(low),high_kind=kind,high_sha=digest(high),
                actuation_low_sha=digest(low),high_estimator_sha=digest(high),
                encoder_sha=digest(high),normalization_sha=signature([digest(high),digest(low)]),
                action_map_sha=signature(["23 native affine channels",SCALE.tolist(),digest(REPO/"learning/multimodal/sensors.py")]),
                inference_protocol_sha=signature(PROTOCOL))


def candidates(seed):
    locks=read(PREV/"A/legacy-lock.json")
    h=next(x for x in locks if x["method"]=="H9" and x["identity"]=="best" and x["seed"]==seed)
    if digest(h["deploy"])!=h["deploy_sha256"]: raise ValueError("H9 source digest changed")
    highs={"H9":Path(h["deploy"]),"belief":PREV/f"C/belief/seed{seed}/full.pt"}
    lows={"old":LEGACY/f"A/low/seed{seed}/block0/deploy.pt","warm":PREV/f"B/warm/seed{seed}/full.pt",
          "trained":PREV/f"B/L-BC/seed{seed}/block2/full.pt"}
    return highs,lows


def terms(start,end,action,goal):
    from scripts.multimodal.mm04_de_learning import potential
    steps=int(end["steps"]-start["steps"])
    if not 1<=steps<=10: raise ValueError(("substeps",steps))
    phase=start["phase"]
    def phi(o):
        return potential(phase,o["xy"],o["station"],o["parking"],o["velocity"],o["object"],goal)
    rate=-.002*(np.maximum(np.asarray(end["force"])-20,0).sum()/20+np.mean(np.abs(action)>=.999))
    event=2.*(end["phase"]-phase)
    failure=end["failure"]
    penalty=-(1.+int("support" in str(failure) or "contact" in str(failure))) if failure else 0.
    return dict(rate=float(rate*steps/10),potential=.2*(phi(end)-phi(start)),event=event,failure=penalty)


def masks(steps,terminated,truncated):
    if not 1<=steps<=10 or terminated and truncated: raise ValueError("Invalid boundary")
    return (0. if terminated else GAMMA**(steps/10.),0. if terminated or truncated else (GAMMA*.95)**(steps/10.))


def gae(reward, value, next_value, substeps, terminated, truncated):
    advantages=np.empty(len(reward),np.float32)
    carry=0.
    for i in range(len(reward)-1,-1,-1):
        boot,trace=masks(int(substeps[i]),terminated[i],truncated[i])
        carry=float(reward[i])+boot*float(next_value[i])-float(value[i])+trace*carry
        advantages[i]=carry
    return advantages
