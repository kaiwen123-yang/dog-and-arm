"""Run the frozen u1 policy on the fixed Piper and unactuated virtual door."""
import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
import torch

from .history import DeskHistory
from .judge_open import DeskTrace
from .policy import Policy, build_goal, file_sha256


def simulate(fixture, reference, bundle, output, rate, calibration=None):
    torch.set_num_threads(1)
    if not np.isfinite(rate) or not 0 < rate <= 1:
        raise ValueError("The reference phase rate must be in (0, 1]")
    model = mj.MjModel.from_xml_path(str(fixture))
    policy = Policy(bundle, "cpu")
    period = policy.manifest["policy_dt"]
    if (model.nq, model.nv, model.nu, model.neq) != (9, 9, 7, 1) or not np.isclose(model.opt.timestep, .002):
        raise ValueError("Expected the registered rigid Piper / passive-door scene")
    hinge = model.joint("door_single_hinge")
    if hinge.id in model.actuator_trnid[:, 0] or np.any(model.jnt_type == mj.mjtJoint.mjJNT_FREE):
        raise ValueError("The door must be passive and Piper fixed")
    names = [f"piper_joint{i}" for i in range(1,7)] + ["piper_gripper_joint1", "piper_gripper_joint2"]
    qi = np.array([model.joint(n).qposadr.item() for n in names])
    vi = np.array([model.joint(n).dofadr.item() for n in names])
    actuators = [model.actuator(n+"_motor").id for n in names[:7]]
    with np.load(reference, allow_pickle=False) as f:
        ref = {k: f[k] for k in f.files}
    source_q = ref["qpos"]
    phases = ref["phase"]
    phase_names = ref["phase_names"]
    if len(source_q) < 2 or phases.shape != (len(source_q),) or phase_names[phases[-1]] != "final":
        raise ValueError("Full retargeted reference must finish with a stationary interval")
    initial = source_q[0]
    h = DeskHistory(policy.manifest, initial[3:7])
    data = mj.MjData(model)
    data.qpos[qi], data.qpos[hinge.qposadr.item()] = initial[23:31], initial[-1]
    mj.mj_forward(model, data)
    trace = DeskTrace(model, np.array(policy.manifest["home_q24"])[16:22], side="front")
    servo_delta = None
    if calibration is not None:
        with np.load(calibration) as f:
            servo_delta = f["delta_rad"]
            if (f["reference_sha256"].item() != file_sha256(reference) or servo_delta.shape != (len(source_q),6)
                    or not np.isfinite(servo_delta).all() or np.max(abs(servo_delta)) > .015000001):
                raise ValueError("Calibration is incompatible with this reference or the 0.015 rad bound")
    decisions = int(np.ceil((len(source_q)-1)/rate))
    substeps = round(period/model.opt.timestep)
    times, states, labels = [0.], [data.qpos.copy()], [phases[0]]
    commands, clipped_log, raw_log = [], [], []
    terminal_error = None
    output.mkdir(parents=True, exist_ok=False)
    for step in range(decisions):
        frame = min(step*rate, len(source_q)-1)
        q, v = data.qpos[qi], data.qvel[vi]
        hist = h.update(q[:6], q[6]-q[7], v[:6], v[6]-v[7])
        goal = build_goal(ref, frame, initial[:3], initial[3:7], phase_rate=rate,
                          reference_tail=policy.manifest["reference_tail"])
        raw, clipped, target = policy.predict(hist, goal)
        if servo_delta is not None:
            target = target.copy()
            delta = servo_delta[int(frame)]
            target[:6] = np.clip(target[:6]+delta, policy.offset[16:22]-policy.scale[16:22],
                                 policy.offset[16:22]+policy.scale[16:22])
        commands.append(target)
        raw_log.append(raw)
        clipped_log.append(clipped)
        ctrl = target.copy()
        ctrl[-1] *= .5
        for _ in range(substeps):
            q0, v0 = data.qpos.copy(), data.qvel.copy()
            data.ctrl[actuators] = ctrl + data.qfrc_bias[vi[:7]] / model.actuator_gainprm[actuators,0]
            mj.mj_step(model, data)
            trace.record(data, q0, v0)
            if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all() or any(w.number for w in data.warning):
                terminal_error = "nonfinite state or solver warning"
                break
        h.applied_target(target)
        times.append(data.time)
        states.append(data.qpos.copy())
        labels.append(phases[min(int((step+1)*rate),len(phases)-1)])
        if terminal_error:
            break
    trace.save(output/"physics.npz")
    np.savez_compressed(output/"trajectory.npz", time_s=times, qpos=states, phase_id=labels, phase_names=phase_names)
    np.savez_compressed(output/"commands.npz", time_s=times[:-1], target7=commands, raw23=raw_log, clipped23=clipped_log)
    summary = dict(task="PiperH-Desk-Hybrid-v1", direction="pull", target_deg=60, device="cpu", mujoco=mj.__version__,
                   controller="frozen source u1, tracking a rigid-base retargeted reference",
                   servo_calibration_sha256=file_sha256(calibration) if calibration else None,
                   initial_state_only=True, door_actuators=0, policy_period_s=period, phase_rate=rate,
                   source_policy_manifest_sha256=file_sha256(bundle/"manifest.json"),
                   scene_sha256=file_sha256(fixture), reference_sha256=file_sha256(reference),
                   decision_count=len(commands), planned_decisions=decisions, integrated_s=data.time,
                   final_door_deg=float(np.rad2deg(data.qpos[hinge.qposadr.item()])), termination=terminal_error)
    (output/"simulation.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary), flush=True)
    if terminal_error:
        raise RuntimeError(terminal_error)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ["fixture", "reference", "bundle", "output"]:
        p.add_argument(arg, type=Path)
    p.add_argument("--phase-rate", type=float, default=1.)
    p.add_argument("--servo-calibration", type=Path)
    a = p.parse_args()
    simulate(a.fixture, a.reference, a.bundle, a.output, a.phase_rate, a.servo_calibration)
