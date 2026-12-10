"""Validate the 5,000 declared draws. No held-out or extra measurement episodes."""
from scripts.mm08.io8 import *
from collections import Counter
from zipfile import ZipFile
import numpy as np
import sys

def state(p):
    s=p.stat()
    if not s.st_size or p.is_symlink():raise ValueError(p.name)
    return [s.st_size,s.st_mtime_ns,s.st_ino]
def inspect(p,draw):
    ident=p.name
    files=[p/k for k in ("spec.json","result.json","labels.npy","motion.npz","wrist.npz")]
    before=list(map(state,files))
    s=read(files[0]);r=read(files[1])
    if not (r["id"]==s["name"]==ident and r["mode"]==s["mode"]=="capture" and s["split"]==r["split"]=="train"
        and r["draw"]==draw["id"] and s["i"]==draw["draw_index"] and s["end"]==3 and r["paid"]>0 and
        (r["events"]==3 or r["first_failure"])):raise ValueError("draw or terminal identity")
    n=r["paid"]
    labels=np.load(files[2],mmap_mode="r")
    if labels.shape!=(n,122) or not np.isfinite(labels).all():raise ValueError("bad labels")
    with np.load(files[3]) as a:
        q,v,t,c=(a[k] for k in ("qpos","qvel","t","controls"))
        if not (len(q)==len(v)==len(t)==n+1 and len(c)==n and (np.diff(t)>0).all() and np.isfinite(q).all() and np.isfinite(v).all()):raise ValueError("bad motion")
        root=hashlib.sha256(q[0].tobytes()+v[0].tobytes()).hexdigest()
    with np.load(files[4]) as a:
        stamp=a["image_t"];frames=len(stamp)
        if frames<1 or not np.isfinite(stamp).all() or not (np.diff(stamp)>0).all():raise ValueError("camera clock")
        if len(a["image_index"])!=n+1 or int(a["image_index"][-1])!=frames-1:raise ValueError("camera index")
        for k,shape in {"rgb":(frames,128,128,3),"depth":(frames,128,128),"depth_valid":(frames,128,128),
                        "proprio":(n+1,52),"executor":(n,4),"oracle":(n,25)}.items():
            x=a[k]
            if x.shape!=shape or (x.dtype.kind=="f" and not np.isfinite(x).all()):raise ValueError(k+" shape or finite")
        if a["rgb"][0].max()==a["rgb"][0].min():raise ValueError("blank first frame")
    if before!=list(map(state,files)):raise ValueError("modified while reading")
    return dict(id=ident,draw=r["draw"],task=r["task"],physical=root,frames=frames,paid=n,events=r["events"],
                bytes=sum(v[0] for v in before),state=before,at=r["at"],yaw=draw["perturbation"]["yaw"])
def audit():
    folder=R/"audit/views"
    train=read(R/"splits/train.json")
    assert sha(R/"splits/train.json")==read(R/"splits/lock.json")["panels"]["train"]["sha"]
    declared=[x for x in read(R/"plans/initial.json") if x["name"].startswith("view-")]
    assert len(declared)==5000==len(set(x["i"] for x in declared))
    good=[];bad=[];seen=set();finished=0
    for s in declared:
        p=R/"cases"/s["name"]
        if not (p/"result.json").exists():continue
        finished+=1
        receipt=folder/(s["name"]+".json")
        try:
            row=read(receipt) if receipt.is_file() else None
            if row is None or row["state"]!=[state(p/k) for k in ("spec.json","result.json","labels.npy","motion.npz","wrist.npz")]:
                row=inspect(p,train[s["i"]]);write(receipt,row)
            if row["physical"] in seen:raise ValueError("duplicate physical start")
            seen.add(row["physical"]);good.append(row)
        except Exception as exc:bad.append(dict(name=p.name,reason=repr(exc)))
        if finished%100==0:write(R/"audit/views-progress.json",dict(at=now(),checked=finished,bad=len(bad)))
    report=dict(at=now(),declared=len(declared),completed=finished,valid=len(good),bad=bad,
                counts=Counter(x["task"] for x in good),frames=sum(x["frames"] for x in good),logical_bytes=sum(x["bytes"] for x in good),
                reached=sum(x["events"]>=3 for x in good),failures=sum(x["events"]<3 for x in good),
                dropped_duplicate_or_invalid=len(bad),last=good[-1]["id"] if good else None,
                scope="wrist RGB-D, motion, timing and labels. Training only, both successes and failures. No diagnostic measure-view rows.")
    write(R/"audit/views-live.json",report)
    print(report|dict(bad=bad[:3]),flush=True)
    return finished
if __name__=="__main__":
    from scripts.mm08.runtime import mutex
    with mutex(R/"view-audit.lock",False):
        while True:
            if audit()==5000 or "--watch" not in sys.argv or (R/"audit/STOP_VIEWS").exists():break
            time.sleep(40)
