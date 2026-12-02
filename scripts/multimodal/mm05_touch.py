"""Target real contact onsets using the unspent E probe budget and existing solved training prefixes."""
import sys
from pathlib import Path
import numpy as np
import torch
from scripts.multimodal.mm03_a_train import save
from scripts.multimodal.mm04_de import instruction
from scripts.multimodal.mm05_common import *
from scripts.multimodal.mm05_native import read_snapshot,write_snapshot,World
from scripts.multimodal.mm05_policy import Group
from scripts.multimodal.mm05_rollout import prefix
from scripts.multimodal.mm05_q import row


def prepare():
    folder=ROOT/"E/touch-starts";folder.mkdir(exist_ok=True,parents=True)
    starts=[]
    for p in sorted((ROOT/"D/bank").glob("*/bank.json")):
        case=read(p);f=np.load(p.parent/"episode/contact.npy")
        matches=np.flatnonzero((f>.01).any(1))
        if not len(matches):continue
        onset=int(matches[0]);target=onset-1
        old=max((s for s in case["points"] if s["tick"]<=target),key=lambda s:s["tick"])
        dest=folder/(p.parent.name+".pkl")
        if not dest.exists():
            s=read_snapshot(old["path"]);w=World(s["job"]);w.restore(s)
            while w.ticks<target:w.step(None)
            # Store an incremental writer prefix against the actual construction snapshot.
            new=w.snapshot();new["writer_parent"]=old["path"]
            # restore() owns the lists it received, so use the immutable file's original lengths.
            orig=read_snapshot(old["path"])
            new["arrays"]={k:v[len(orig["arrays"].get(k,[])):] for k,v in new["arrays"].items()}
            write_snapshot(dest,new)
        starts.append(old|dict(path=str(dest),tick=target,episode=str(p.parent/"episode"),old=old["path"],teacher_cost=(target-old["tick"])*10))
    write(folder/"index.json",dict(starts=starts,teacher_recovery_substeps=sum(s["teacher_cost"] for s in starts)))
    return starts


def run():
    starts=prepare();totals=[]
    for seed in SEEDS:
        dest=ROOT/f"E/{seed}/first-touch";dest.mkdir(parents=True,exist_ok=True)
        if (dest/"index.json").exists():totals.append(read(dest/"index.json"));continue
        prior=read(ROOT/f"E/{seed}/probes/index.json")
        remaining=81920-prior["substeps"]
        anchors=[];paid=0
        ident=read(ROOT/"A/A0-initial-parent.json")["selected"][str(seed)];g=Group(ident)
        for pt in starts:
            if remaining-paid<60:break
            path=dest/Path(pt["path"]).stem
            if (path/"receipt.json").exists():
                rec=read(path/"receipt.json");anchors.extend(rec["anchors"]);paid+=rec["substeps"];continue
            snap=read_snapshot(pt["path"]);j=snap["job"]|dict(role="probe",origin="restored_teacher_start",method="E-first-touch")
            w=World(j);o=w.restore(snap,True)
            g.reset({0:instruction(j["side"],j["goal"])});rawpt=pt|dict(path=str(Path(pt["episode"]).parent/"prefix_identity.pkl"))
            prefix(g,0,rawpt);feat=g.observe({0:o})[0]
            n0=w.j.steps;ar=[];picked=[]
            for k in range(6):
                state=g.capture()
                before=w.snapshot()
                # Snapshot lists are live until the next step. Publish the pre-action boundary first.
                native=path/f"candidate{k}.pkl"
                before["writer_parent"]=pt["path"]
                original=read_snapshot(pt["path"])
                before["arrays"]={name:values[len(original["arrays"].get(name,[])):] for name,values in before["arrays"].items()}
                write_snapshot(native,before)
                nxt=w.step(feat["action"]);nf=g.observe({0:nxt})[0]
                rr=row(ident,j["id"],"student",feat,nf,o,nxt,j["goal"],k==5 and not nxt["done"]);ar.append(rr)
                if not np.any(o["force"]>.01) and np.any(nxt["force"]>.01):
                    loc=path/"policy.pt"
                    state={key:(v[:,:1].clone() if key in ("hidden","aug_hidden") else v[:1].clone() if torch.is_tensor(v) else v[:1].copy()) for key,v in state.items()}
                    save(loc,dict(state=state,feature=feat,obs=o))
                    picked.append(dict(mode="first_contact",native=str(native),policy=str(loc),scene=j["scene"],side=j["side"],goal=j["goal"],
                       trajectory="first-touch-"+j["id"],parent=pt["path"],tick=k))
                    break
                native.unlink();o=nxt;feat=nf
                if nxt["done"]:break
            s=w.j.steps-n0;anchors.extend(picked);paid+=s
            np.savez_compressed(path/"rows.npz",**{key:np.asarray([r[key] for r in ar]) for key in ar[0] if key not in ("source","actuation_low_sha")})
            write(path/"receipt.json",dict(anchors=picked,substeps=s,scene=j["scene"],trajectory=j["id"]))
        record=dict(anchors=anchors,substeps=paid,training_probe_substeps_with_prior=paid+prior["substeps"],
            source="targeted pre-contact native snapshots; raw current student only")
        write(dest/"index.json",record);totals.append(record)
    write(ROOT/"E/touch-complete.json",dict(by_seed=totals,teacher_substeps=sum(p["teacher_cost"] for p in starts)))
if __name__=="__main__":run()
