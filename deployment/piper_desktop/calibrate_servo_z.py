"""Calibrate a bounded vertical servo correction from one previous simulated opening."""
import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from .policy import file_sha256


def calibrate(scene, reference, baseline, output):
    model = mj.MjModel.from_xml_path(str(scene))
    desired, actual = mj.MjData(model), mj.MjData(model)
    meta = json.loads((baseline/"simulation.json").read_text())
    if (meta["reference_sha256"] != file_sha256(reference) or meta["scene_sha256"] != file_sha256(scene)
            or meta["phase_rate"] != 1 or meta.get("servo_calibration_sha256") or meta["termination"]):
        raise ValueError("Calibration requires the completed uncorrected original-rate simulation")
    source_log = baseline/"trajectory.npz"
    with np.load(source_log) as f:
        measured = f["qpos"]
        clock = f["time_s"]
    with np.load(reference) as f:
        ref = f["qpos"]
        gain = f["arm_gain"]
        phase = f["phase_names"][f["phase"]]
    if len(ref) != len(measured) or not np.allclose(clock,.02*np.arange(len(ref)),atol=1e-7,rtol=0):
        raise ValueError("The calibration and reference clocks must match")
    arm = [model.joint(f"piper_joint{i}").qposadr.item() for i in range(1,7)]
    fingers = [model.joint(f"piper_gripper_joint{i}").qposadr.item() for i in (1,2)]
    site = model.site("p4_grasp").id
    z_error = np.empty(len(ref))
    for i, state in enumerate(ref):
        desired.qpos[arm], desired.qpos[fingers] = state[23:29], state[29:31]
        actual.qpos[:] = measured[i]
        mj.mj_kinematics(model, desired)
        mj.mj_kinematics(model, actual)
        z_error[i] = desired.site_xpos[site,2] - actual.site_xpos[site,2]
    # Use only repeatable low-frequency error in the vertical axis. The hinge plane,
    # target angle, two gripper fingers, and frozen policy weights remain independent.
    ramp_steps = 50
    start = np.flatnonzero(phase == "approach_arm")[0]
    end = np.flatnonzero(phase == "release")[0] + ramp_steps
    indices = np.arange(len(ref))
    blend = np.clip(np.minimum(indices-start,end-indices)/ramp_steps,0.,1.)
    blend = blend**2*(3-2*blend)
    smooth_z = np.convolve(np.pad(z_error,5,mode="edge"),np.ones(11)/11,mode="valid")
    z = blend * np.clip(smooth_z,-.004,.004)
    delta = np.clip(gain[:,:,2]*z[:,None],-.015,.015)
    output.mkdir(parents=True, exist_ok=False)
    np.savez(output/"servo.npz", delta_rad=delta, reference_sha256=file_sha256(reference))
    version = "PiperH-Desk-Hybrid-v1/close-servo-z1" if meta.get("direction") == "close" else "PiperH-Desk-Hybrid-v1/servo-z1"
    report = dict(version=version, baseline_trajectory_sha256=file_sha256(source_log),
                  source=meta, calibration_physics_episodes=1, actor_updates=0,
                  method="11-frame mean vertical TCP tracking error, 4 mm cap, 1 s smooth edge windows, reference damped Jacobian, 0.015 rad per-axis cap",
                  max_vertical_compensation_m=float(np.max(np.abs(z))),
                  max_joint_rad=np.max(np.abs(delta),axis=0).tolist(),
                  calibration_sha256=file_sha256(output/"servo.npz"))
    (output/"calibration.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("scene","reference","baseline","output"):
        p.add_argument(name,type=Path)
    a = p.parse_args()
    calibrate(a.scene,a.reference,a.baseline,a.output)
