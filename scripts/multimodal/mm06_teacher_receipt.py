"""Summarize actual observation delivery, native teacher outcomes and source-labelled coverage."""
import numpy as np
from pathlib import Path
from scripts.multimodal.mm05_common import read,write
from scripts.multimodal.mm06_features import ROOT,manifest,prepare_labels,PHASE_GROUP
def run():
    result=[]
    for member in manifest()["episodes"]:
        if member["source"]!="P6-active-look":continue
        d=Path(member["path"]);native=read(d.parent/"result.json");look=read(d.parent/"look.json")
        with np.load(prepare_labels(member)) as p:
            z=p["targets"];mask=p["mask"];seen=z[:,23]>0
            idx=np.load(d/"image_index.npy",mmap_mode="r")[:len(z)]
            t=np.load(d/"t.npy",mmap_mode="r")[:len(z)]
            phase=np.load(d/"judge_phase.npy",mmap_mode="r")
            ok=np.load(d/"expert_label_valid.npy",mmap_mode="r").astype(bool)
            first=np.flatnonzero(seen);visible_ids=np.unique(idx[seen]);all_ids=np.unique(idx)
            result.append(dict(scene=member["scene"],side=member["side"],goal=member["goal"],
                 variant=read(d/"metadata.json")["mm06_teacher_variant"],path=str(d),paid_substeps=native["paid_substeps"],
                 success=native["success"],events=native["ordered_event_count"],first_failure=native["first_failure"],
                 eligible_teacher_rows=int(ok.sum()),stage_valid_rows=[int((ok&(PHASE_GROUP[phase]==i)).sum()) for i in range(6)],
                 visible_exposures=len(visible_ids),total_exposures=len(all_ids),first_effective_exposure_s=float(t[first[0]]) if len(first) else None,
                 legal_settle_s=native.get("peak_continuous_settle_s"),grasp_passed=native["ordered_event_count"]>=4,
                 selected_wrist_shift_rad=look["selected_shift_rad"]))
    write(ROOT/"A/teacher-observation.json",dict(source="engineering teacher with executed wrist observation",full_attempts=len(result),
        paid_native_2ms_substeps=sum(x["paid_substeps"] for x in result),student_decisions=0,successes=sum(x["success"] for x in result),
        valid_teacher_labels=sum(x["eligible_teacher_rows"] for x in result),visible_exposures=sum(x["visible_exposures"] for x in result),
        total_exposures=sum(x["total_exposures"] for x in result),episodes=result))
if __name__=="__main__":run()

