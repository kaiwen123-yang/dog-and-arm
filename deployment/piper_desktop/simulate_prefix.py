"""Integrate only the no-contact pull pregrasp, querying frozen u1 on simulated feedback."""
import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
import torch

from .history import DeskHistory
from .policy import Policy, build_goal


def simulate(fixture, bundle, output):
    torch.set_num_threads(1)
    policy = Policy(bundle, "cpu")
    model = mj.MjModel.from_xml_path(str(fixture/"fixture.xml"))
    data = mj.MjData(model)
    with np.load(fixture/"pregrasp.npz") as archive:
        ref = {k: archive[k] for k in archive.files}
    names = [f"piper_joint{i}" for i in range(1, 7)] + ["piper_gripper_joint1", "piper_gripper_joint2"]
    qi = [model.joint(n).qposadr.item() for n in names]
    vi = [model.joint(n).dofadr.item() for n in names]
    limits = np.asarray([model.joint(n).range for n in names[:6]])
    actuators = [model.actuator(n+"_motor").id for n in names[:7]]
    hinge = model.joint("door_single_hinge").qposadr.item()
    r0 = ref["qpos"][0]
    history = DeskHistory(policy.manifest, r0[3:7])
    data.qpos[qi], data.qpos[hinge] = r0[23:31], r0[-1]
    mj.mj_forward(model, data)
    failures, log = [], []
    min_distance = float("inf")
    steps = 0
    output.mkdir(parents=True, exist_ok=False)
    if abs(model.opt.timestep-.002) > 1e-10:
        raise ValueError("Expected ten 2 ms integration steps per decision")
    for t in range(len(ref["qpos"])):
        q = data.qpos[qi]
        v = data.qvel[vi]
        hist = history.update(q[:6], q[6]-q[7], v[:6], v[6]-v[7])
        goal = build_goal(ref, t, r0[:3], r0[3:7], reference_tail=policy.manifest["reference_tail"])
        _, _, target = policy.predict(hist, goal)
        history.applied_target(target)
        log.append([t, *data.qpos, *target])
        ctrl = target.copy()
        ctrl[-1] *= .5  # simulation controls one of two coupled fingers
        for _ in range(10):
            data.ctrl[actuators] = ctrl + data.qfrc_bias[vi[:7]] / model.actuator_gainprm[actuators, 0]
            mj.mj_step(model, data)
            steps += 1
            p = data.site("p4_grasp").xpos - data.site("door_single_front_handle").xpos
            min_distance = min(min_distance, float(np.linalg.norm(p)))
            for contact in data.contact:
                geoms = [model.geom(g).name for g in contact.geom]
                bodies = [model.body(model.geom_bodyid[g]).name for g in contact.geom]
                if any(b.startswith("piper_") for b in bodies):
                    failures.append(dict(step=steps, contact=geoms, bodies=bodies))
                    break
            arm = data.qpos[qi[:6]]
            if np.any(arm < limits[:,0]) or np.any(arm > limits[:,1]):
                failures.append(dict(step=steps, reason="joint outside source position limit"))
            if not np.isfinite(data.qpos).all() or any(w.number for w in data.warning):
                failures.append(dict(step=steps, reason="simulation warning"))
            if failures:
                break
        if failures:
            break
    final_frame = min(len(log), len(ref["qpos"])-1)
    angles = data.qpos[qi]
    ref_width = ref["qpos"][final_frame, 29] - ref["qpos"][final_frame, 30]
    result = dict(scope="simulated no-contact pregrasp only", mujoco=mj.__version__, device="CPU",
                  model_dof=int(model.nv), decisions=len(log), physics_steps=steps,
                  integrated_seconds=data.time, planned_decisions=len(ref["qpos"]),
                  completed_without_contact_or_limit=not failures, failures=failures,
                  min_tcp_to_handle_center_m=min_distance, hinge_final_deg=float(np.rad2deg(data.qpos[hinge])),
                  final_arm_reference_error_rad=(angles[:6]-ref["qpos"][final_frame,23:29]).tolist(),
                  final_jaw_reference_error_m=float(angles[6] - angles[7] - ref_width))
    np.save(output/"decision_qpos_target.npy", np.array(log))
    (output/"summary.json").write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result))
    return not failures


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("fixture", "bundle", "output"):
        parser.add_argument(name, type=Path)
    a = parser.parse_args()
    raise SystemExit(0 if simulate(a.fixture, a.bundle, a.output) else 2)
