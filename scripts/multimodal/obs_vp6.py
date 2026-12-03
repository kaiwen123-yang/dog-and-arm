"""Estimated-navigation P6 engineering diagnostic. Other P6 dependencies stay explicit."""
import argparse
from pathlib import Path
import time
import numpy as np
import torch
from scripts.multimodal.mm05_common import read,write,digest
from scripts.multimodal.obs_budget import native_slot,attempt,settle
from scripts.multimodal.obs_native import World,draw
from scripts.multimodal.obs_estimator import load_encoder,language,episode,predict,error,metrics
from scripts.p6_base import BaseDrive

DEPENDENCIES={
    "learned_relative_station_xy_heading":"RGB-D, encoders, previous action, analytic-low state, instruction. Full recurrent exposure history. Predicted body-frame xy and yaw replace absolute station/base pose for nav commands in this prefix.",
    "base_latch_and_hysteresis":"P6 navigation mode transitions and arm branch selected by simulator P6 shadow phase. Privileged.",
    "base_execution":"LocalVelocityTeacher geometry, encoder/gyro, request PI/stance. Feedforward qfrc_bias remains original simulated executor.",
    "true_base_velocity_and_orientation":"Shadow uses original qpos/qvel, roll/pitch, yaw, world xy, speed/yaw-rate, tilt, and filtered drive references; true roll/pitch/speed only for shadow phase, failure and guidance.",
    "arm_and_gripper":"P6 joint targets use privileged handle site/grip pose, TCP, support, mount transforms, hinge/angle, target opening, phase/elapsed and model IK. Predicted handle/axis are scored offline; they are not sufficient to replace this complete branch.",
    "contact_and_support":"P6 shadow, hold/release and failure use native finger forces/bilateral loading, net door force, slippery wheel contacts, stability, joint saturation, TCP geometry and phase dwell. No deployable replacements validated.",
    "limits_and_judge":"Original 12-event judge uses all privileged criteria and remains evaluation-only. Its prefix-terminal rule is recorded separately from physical termination.",
    "runtime_identity":"PARTIALLY PRIVILEGED ESTIMATED NAVIGATION + P6 ARM/PHASE + ANALYTIC LOW. Engineering diagnostic only. Not eligible for unprivileged V-P6 or V-ANA score."
}
def navigation(root,spec,i):
    job=draw("development",i)|dict(id=f"A-estP6-navigation-dev{i:03}",role="prefix",method="estimated-nav-P6-privileged-phase-arm",look=read(root/"A/selection.json")["selected"],size=spec["resolution"])
    dest=root/"A/vp6"/job["id"]
    if (dest/"result.json").exists():
        r=read(dest/"result.json");settle(root,"prefix",job["id"],r["paid_substeps"],r["paid_decisions"],result=str(dest/"result.json"));return r
    model=load_encoder(spec["weights"],"cuda");elapsed=0.;history=None;pred=None;controller=None
    with native_slot(root):
        w=World(root,job)
        try:
            o=w.observe();controller=BaseDrive(w.m,w.d,w.cfg)
            attempt(root,"prefix",job["id"],10000); records=[]
            with torch.no_grad():
                while not o["done"] and w.j.i<2 and w.j.steps<10000:
                    if o["image"] is not None:
                        images=[torch.as_tensor(np.ascontiguousarray(a),device="cuda")[None] for a in o["image"]]
                        vis=model.encode_image(*images)
                        legal=torch.as_tensor(np.r_[o["p"],o["prev"],o["executor"],language(job)],dtype=torch.float32,device="cuda")
                        pred,_,history=model.sequence(vis[:,None],legal[None,None],history)
                        pred=pred[0,0].cpu().numpy()
                    if pred is None:raise ValueError("No initial RGB-D exposure")
                    cmd=o["expert"].copy()
                    if w.teacher.phase in ("approach_base","settle"):
                        mode="approach" if w.teacher.phase=="approach_base" else "hold"
                        yaw=float(np.arctan2(pred[2],pred[3]))
                        # P6 wheel_commands accepts body-relative nav errors when the
                        # local state origin/yaw are zero. Only yaw-rate enters its PI.
                        state=dict(xy=np.zeros(2),yaw=0.,yaw_rate=float(np.dot(o["p"][-3:],-o["p"][-6:-3])))
                        controller.wheel_commands(w.d,np.asarray(pred[:2]),yaw,mode,state=state,emit=False)
                        cmd[:2]=[controller.last_speed,controller.effective_yaw_request]
                        ramp=2. if job["look"]=="look0" else 2.6
                        if w.d.time<ramp:cmd[:2]=0.
                    records.append([w.d.time,*pred[:4],*cmd[:2]])
                    o=w.step(cmd,source="estimated_nav_partially_privileged")
            row=w.finish(dest,truncated=not o["done"])
            row.update(eligibility="partially privileged, not V-P6 formal",estimator_sha=spec["sha256"],nav_settle=row["ordered_event_count"]>=2,
                dependency_inventory=DEPENDENCIES)
            write(dest/"result.json",row)
            np.save(dest/"nav-requests.npy",np.asarray(records,"f"))
            settle(root,"prefix",job["id"],row["paid_substeps"],row["paid_decisions"],result=str(dest/"result.json"))
        finally:w.close()
    return row
def paired(root,spec):
    model=load_encoder(spec["weights"]);rows=[]
    for i in range(4):
        select=read(root/"A/selection.json")["selected"]
        donor=draw("development",i+4)
        inputs=(("new-look",root/f"A/prefixes/A-{select}-dev{i:03}/episode",None),
            ("old-look",root/f"A/prefixes/A-oldpulse-dev{i:03}/episode",None),
            ("same-geometry-alt-appearance",root/f"A/prefixes/A-{select}-dev{i:03}/episode",donor),
            ("same-alt-appearance-other-geometry",root/f"A/prefixes/A-{select}-dev{i+4:03}/episode",None))
        for name,ep,alt in inputs:
            a=episode(root,ep,spec["resolution"],alternate=alt);z=predict(model,a);e=error(z,a["truth"])
            rows.append(dict(pair=i,kind=name,source=str(ep),actual_physical_initial=a["job"]["perturbation"],appearance_draw=(alt or a["job"])["id"],
                all=metrics(e,np.ones(len(e),bool)),near=metrics(e,a["near"]),center_visible=int(a["view"][:,0].sum()),
                partial_handle_visible=int(a["view"][:,1].sum()),all_exposures=len(e),evaluation="paired full causal histories with independent rendered appearance; no new physics"))
    write(root/"A/paired-diagnostics.json",dict(selected=spec["sha256"],paired=rows))
def navigation_diagnosis(root):
    rows=[]
    for ep in sorted((root/"A/vp6").glob("*/episode")):
        native=np.load(ep/"oracle.npy",mmap_mode="r");requests=np.load(ep.parent/"nav-requests.npy",mmap_mode="r")
        true=np.linalg.norm(native[:,:2],axis=-1);close=int(np.argmin(true))
        yaw=np.rad2deg(np.arctan2(native[:,2],native[:,3]))
        rows.append(dict(id=ep.parent.name,closest_station_m=float(true[close]),true_yaw_error_at_closest_deg=float(yaw[close]),
            end_station_m=float(true[-1]),estimated_station_at_end_m=float(np.linalg.norm(requests[-1,1:3])),
            end_true_yaw_error_deg=float(yaw[-1]),end_est_yaw_error_deg=float(np.rad2deg(np.arctan2(requests[-1,3],requests[-1,4]))),
            initial_station_m=float(true[0]),nonzero_forward_rows=int((abs(requests[:,-2])>1.e-5).sum()),
            nonzero_yaw_rows=int((abs(requests[:,-1])>1.e-5).sum()),rows=len(requests)))
    write(root/"A/navigation-diagnosis.json",dict(cases=rows,source="Retained native outcomes, online estimates and actually applied analytic-low requests. At last observed pre-action state; not a counterfactual success claim."))

def run(root):
    root=Path(root);best=read(root/"A/estimator-best.json");spec=best["selected"]
    if best["needs_256"]:raise ValueError("Third registered estimation configuration pending")
    write(root/"A/vp6-dependencies.json",DEPENDENCIES)
    rows=[navigation(root,spec,i) for i in range(8)]
    paired(root,spec);navigation_diagnosis(root)
    nav=sum(r["ordered_event_count"]>=2 for r in rows)
    teacher=read(root/"A/dev-members.json")["cases"][:8]
    by_side={side:[sum(r["ordered_event_count"]>=2 for r in rows if r["draw"]["side"]==side),sum(r["draw"]["side"]==side for r in rows)] for side in ("pull","push")}
    nav_ok=nav/len(rows)>=.90
    out=best|dict(gate_passed=bool(best["target_met"] and nav_ok and read(root/"A/selection.json")["dynamic_passed"]),
            navigation_evidence=dict(supports_limited_pilot=bool(all(s[0]>0 for s in by_side.values()) and read(root/"A/selection.json")["dynamic_passed"]),
                navigation_passed=nav_ok,threshold=.90,eligible_frozen_estimator=spec["sha256"],
                numerator=nav,denominator=len(rows),same_start_teacher_numerator=sum(r["events"]>=2 for r in teacher),
                side_counts=by_side,paired_draws=[r["draw"]["draw_index"] for r in rows],
                valid_sustained_wrist_both_sides=read(root/"A/selection.json")["dynamic_passed"],
                failures=[dict(draw=r["draw"]["id"],first_failure=r["first_failure"],budget_truncated=r["truncated"],events=r["ordered_event_count"]) for r in rows if r["ordered_event_count"]<2],
                basis="Visible, actual wrist path on both sides; at least one independently settled estimated-navigation prefix per side supports only a limited pilot; registered 90% target reported separately."),
            short_closed_loop_passed=nav_ok,short_closed_loop_cases=8,short_closed_loop_settled=nav,per_side=by_side,
            same_attempt_teacher_settled=sum(r["events"]>=2 for r in teacher),closed_loop_identity=DEPENDENCIES["runtime_identity"],
            gate_interpretation="engineering target and finite closed-loop confirmation, not a theorem or proof of full-task possibility",
            formal_V_P6_eligible=False,waiting=None,awaiting=None)
    write(root/"A/vp6-navigation.json",dict(rows=[dict(draw=r["draw"]["id"],events=r["ordered_event_count"],failure=r["first_failure"],
        substeps=r["paid_substeps"],settled=r["ordered_event_count"]>=2,force_peak_N=r["peak_net_door_n"]) for r in rows],
        model=spec["sha256"],dependencies=DEPENDENCIES))
    write(root/"A/estimator-selection.json",out)
if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--root",type=Path,required=True)
    run(ap.parse_args().root)

