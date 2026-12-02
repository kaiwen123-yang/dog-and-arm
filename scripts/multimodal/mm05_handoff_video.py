"""Publish a recorded training failure from the first completed starter rotation."""
from collections import Counter
import numpy as np
import torch
from scripts.multimodal.mm05_common import *
from scripts.multimodal.mm05_delivery import PUB
from scripts.multimodal.mm03_videos import render


def make():
    rows=[]
    for s in SEEDS:
        folder=ROOT/f"D/starter/M05-starter/{s}/block1"
        for p in sorted((folder/"rollouts").glob("*/collected.pt")):
            if int(p.parent.name)>=32:break
            rec=torch.load(p,map_location="cpu",weights_only=False)
            for path in rec["actual"]["cases"]:
                case=Path(path);j=read(case)
                if j["origin"]=="frame0" and j["first_failure"] and not j["teacher_steps"] and (case.parent/"episode/t.npy").exists():
                    rows.append((case,j))
    if not rows:raise ValueError("No retained frame-zero failure in the first rotation")
    counts=Counter(j["first_failure"]["reason"] for p,j in rows)
    reason=counts.most_common(1)[0][0];group=sorted((j["physics_steps"],str(p),p) for p,j in rows if j["first_failure"]["reason"]==reason)
    _,_,case=group[(len(group)-1)//2]
    name="M05-starter-first-rotation-training-median"
    video=PUB/f"videos/{name}.mp4";video.parent.mkdir(parents=True,exist_ok=True)
    metadata=render(case,case.parent/"episode",video,"MM05 starter training",False)
    j=read(case);source=read(case.parent/"behavior.json")
    write(PUB/"videos/handoff-selection.json",dict(scope="first 8192 committed pilot decisions per seed",eligible_training_failures=len(rows),
        failure_counts=dict(counts),rule="median physical duration in the modal observed failure class, lower median, path tie-break",
        reason=reason,side=j["side"],goal=j["goal"],scene=j["scene"],ordered_events=j["ordered_event_count"],
        provenance=source,video=str(video.relative_to(REPO)),video_sha256=digest(video),source_case=str(case),render=metadata))
    return video
if __name__=="__main__":print(make())
