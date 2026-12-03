"""Collect exactly identified frozen CUR2 probes before exposing any samples to fitting."""
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
import torch
from scripts.multimodal.mm03_a_train import save
from scripts.multimodal.mm04_de import instruction
from scripts.multimodal.mm05_common import read,write,digest,SEEDS
from scripts.multimodal.mm05_native import read_snapshot,write_snapshot
from scripts.multimodal.mm06_eval import ROOT,lock
from scripts.multimodal.mm06_reward import OLD,reward

COUNTS=dict(no_contact=64,first_touch=64,bilateral_loaded=64,support_or_slip=32,release_exit=32)
OLD_MODES=dict(no_contact="no_contact",first_touch="first_contact",bilateral_loaded="bilateral_loaded",support_or_slip="support_loss",release_exit="release_retreat")

def startup():
    rows={}
    for s in SEEDS:
        base=OLD/f"E/{s}"
        fit=read(base/"fit.json");touch=read(base/"first-touch/index.json")
        rows[s]=dict(fit_sha=digest(base/"fit.json"),fit_anchor_modes=fit["anchors"],
                     post_fit_first_touch=len(touch["anchors"]),legacy_only=True)
    write(ROOT/"E/startup.json",dict(historical=rows,current_parent="D/main/M06-CUR/{seed}/block2/deploy.pt",
          current_fit_status="requires a sealed per-seed current-parent dataset"))


def starts(seed):
    base=OLD/f"E/{seed}"
    prior=read(base/"probes/index.json")["anchors"]+read(base/"first-touch/index.json")["anchors"]
    bank=read(OLD/"D/bank/ready.json")["points"]
    rng=np.random.default_rng(seed+556)
    seen=set();out=[]
    for md,cap in COUNTS.items():
        group=[dict(path=a["native"],scene=a["scene"],side=a["side"],goal=a["goal"],source="archived_handoff") for a in prior if a["mode"]==OLD_MODES[md]]
        phases={"no_contact":[0,1],"first_touch":[2,3],"bilateral_loaded":[3,4,5],"support_or_slip":[0,1,4],"release_exit":[6,7,8,9,10,11]}[md]
        fill=[dict(path=p["path"],scene=p["scene"],side=p["side"],goal=p["goal"],source="teacher_boundary") for p in bank if p["actual_phase"] in phases]
        rng.shuffle(group);rng.shuffle(fill)
        picked=[]
        for p in group+fill:
            if p["path"] in seen:continue
            seen.add(p["path"]);picked.append(p|dict(requested=md))
            if len(picked)==cap:break
        out.extend(picked)
    return out


def context(g,o,feature):
    return dict(hist=g.hist[0].copy(),prev=g.prev[0].copy(),visual=g.visual[0].detach().cpu().numpy(),
                text=g.text[0].detach().cpu().numpy(),state=feature["state"].copy(),age=np.float32(o["time"]-o["image_t"]))


def flags(o,b,slip_limit):
    x=b["risk_substeps"];loss=bool(np.any(x[:,2:6]<.5) or np.any(x[:,6]>slip_limit))
    hit=np.any(b["force"]>.01)
    return dict(first_touch=bool(hit and not np.any(o["force"]>.01)),bilateral_loaded=bool(b["bilateral_substeps"]),
                support_or_slip=loss,release_exit=6<=o["phase"]<=11,no_contact=not hit and not loss)


def observed(b):
    x=b["risk_substeps"]
    return np.asarray([*b["object"],x[:,0].max(),x[:,1].max(),b["bilateral_substeps"]/len(x),
                       *x[:,2:6].mean(0),x[:,6].max()],np.float32)


def collect(seed):
    from scripts.multimodal.mm06_main import package
    from scripts.multimodal.mm06_native import World
    parent=ROOT/f"D/main/M06-CUR/{seed}/block2/deploy.pt"
    sha=digest(parent);dest=ROOT/f"E/{seed}/collection"
    if (dest/"sealed.json").exists():
        j=read(dest/"sealed.json")
        if j["parent_sha256"]!=sha:raise ValueError("CUR2 parent changed")
        return j
    group,actor,_=package(parent)
    plan=starts(seed)
    cm=dict(parent_sha256=sha,source=str(parent),candidate_plan=plan)
    if (dest/"plan.json").exists() and read(dest/"plan.json")!=cm:raise ValueError("Probe plan drift")
    write(dest/"plan.json",cm)
    counts=Counter();episodes=[]
    for index,pt in enumerate(plan):
        folder=dest/f"{index:03d}"
        p=folder/"receipt.json"
        if not p.exists():
            if (folder/"started.json").exists():raise RuntimeError(f"Interrupted probe, paid work requires reconciliation: {folder}")
            snap=read_snapshot(pt["path"])
            if snap["judge"].get("failure") or snap["obs"]["done"]:
                write(p,dict(case=pt,rows=None,anchor=None,student_substeps=0,teacher_substeps=0,reason="terminal boundary"))
            else:
                job=dict(snap["job"],method="M06-CUR",role="probe",id=f"E-{seed}-{index}",origin="archived_boundary",
                         sha=sha,checkpoint=str(parent),prefix_ticks=snap["ticks"])
                world=World(job);o=world.restore(snap,True)
                if world.teacher is None:raise ValueError("Historical teacher recovery state unavailable")
                group.reset({0:instruction(job["side"],job["goal"])})
                group.replay_prefix(0,dict(path=pt["path"],raw_snapshot_prefix=True,tick=snap["ticks"]))
                feat=group.observe({0:o})[0]
                # Re-encode the actual recorded past, then roll forward this immutable CUR2 with its own low and limiter.
                write(folder/"started.json",dict(parent_sha256=sha,source=pt["path"],max_student_substeps=320,max_teacher_substeps=320))
                entries=[];paid=0;anchor=None;recover=0
                original_lengths={k:len(v) for k,v in world.writer.arrays.items()}
                for t in range(32):
                    c=context(group,o,feat)
                    # Save a pre-action state provisionally. Only the selected direction start is retained.
                    if not anchor:
                        native=world.snapshot()
                        native["writer_parent"]=pt["path"]
                        native["arrays"]={k:v[original_lengths.get(k,0):] for k,v in native["arrays"].items()}
                        temp=folder/"pre-action.pkl.zst";write_snapshot(temp,native)
                        group_state=group.capture()
                    b=world.step(feat["action"]);n=b["steps"]-o["steps"];paid+=n
                    nextfeat=group.observe({0:b})[0]
                    modes=flags(o,b,world.cfg["park_slip_limit_m_s"]);target=observed(b)
                    entries.append(dict(**c,proposal=feat["proposal"],applied=feat["act"],physical=feat["action"],
                        next_p=b["p"].copy(),next_visual=group.visual[0].detach().cpu().numpy(),labels=target,
                        actual_dt=np.float32(n*.002),reward=np.float32(reward(o,b)[0]),cont=np.float32(not b["done"]),
                        mode=np.asarray([modes[m] for m in COUNTS],bool)))
                    want=[m for m in [pt["requested"],"first_touch","bilateral_loaded","support_or_slip","release_exit","no_contact"] if modes[m] and counts[m]<COUNTS[m]]
                    if not anchor and want:
                        h=folder/"anchor.pkl.zst";temp.replace(h)
                        sfile=folder/"anchor-group.pt"
                        save(sfile,dict(group=group_state,feature=feat,context=c))
                        anchor=dict(mode=want[0],native=str(h),group=str(sfile),tick=t,
                                    scene=pt["scene"],side=pt["side"],goal=pt["goal"],trajectory=pt["path"])
                    o,feat=b,nextfeat
                    if b["done"]:break
                if anchor:
                    cap=read_snapshot(anchor["native"])
                    recjob=dict(job,role="teacher",method="engineering-teacher-recovery",id=job["id"]+"-teacher")
                    restore=World(recjob);b=restore.restore(cap,True);ys=[]
                    for t in range(32):
                        if b["done"]:break
                        prev=b;b=restore.step(None);recover+=b["steps"]-prev["steps"]
                        ys.append(observed(b))
                    np.save(folder/"teacher-targets.npy",np.asarray(ys))
                tmp=folder/"pre-action.pkl.zst"
                if tmp.is_file():tmp.unlink()
                file=folder/"rows.npz"
                with file.open("wb") as stream:
                    np.savez_compressed(stream,**{k:np.stack([r[k] for r in entries]) for k in entries[0]})
                write(p,dict(parent_sha256=sha,case=pt,source_physics=str(pt["path"]),rows=str(file),sha256=digest(file),
                      anchor=anchor,student_substeps=paid,teacher_substeps=recover,controls=len(entries)))
        row=read(p);episodes.append(str(p))
        if row["anchor"]:counts[row["anchor"]["mode"]]+=1
    ledger=[read(p) for p in episodes]
    result=dict(parent=str(parent),parent_sha256=sha,episodes=episodes,coverage={m:counts[m] for m in COUNTS},
         student_substeps=sum(x["student_substeps"] for x in ledger),teacher_substeps=sum(x["teacher_substeps"] for x in ledger),
         training_scenes=["tr_load","tr_nominal"],validation_scenes=["tr_offset"],sealed_before_fit=True)
    if len(ledger)>256 or max(result["student_substeps"],result["teacher_substeps"])>81920:raise ValueError("Probe budget")
    write(dest/"sealed.json",result)
    return result
