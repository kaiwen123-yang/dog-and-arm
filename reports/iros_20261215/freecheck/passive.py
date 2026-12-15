"""Paired P6 free-door diagnostic for COORD-02. Writes JSON to stdout only.

Run on D54 with the existing MuJoCo 3.3.0 environment, see passive.md.
The folder passed as --scene is the P6 source tree, including its meshes.
The --evidence folder contains receipts/ and either delivery/ or run/.
"""
import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import sys

os.environ.update(CUDA_VISIBLE_DEVICES="", MUJOCO_GL="disable", OMP_NUM_THREADS="1",
                  OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
sys.dont_write_bytecode = True
import mujoco as mj
import numpy as np


def check(condition, label):
    if not condition:
        raise ValueError(label)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def build_model(scene, env, inertia):
    # Same stage, perturbation and door parameters as load_response/pilot.py.
    cfg = scene.settings("push", 1)
    cfg["perturbation"] = {k: env[k] for k in ("dx", "dy", "wheel_mu", "finger_mu")}
    cfg["perturbation"]["yaw"] = env["yaw_deg"]
    check((cfg["target_angle_deg"], cfg["angle_tolerance_deg"], cfg["post_hold_s"]) ==
          (25., 2., 3.), "changed post-release target")
    m = scene.build(cfg)
    leaf = m.body("door_single_leaf").id
    hinge = m.joint("door_single_hinge")
    vid = int(hinge.dofadr[0])
    check(hinge.id not in m.actuator_trnid[:, 0] and m.jnt_stiffness[hinge.id] == 0,
          "unexpected actuator or spring at hinge")
    check(m.opt.timestep == .002 and m.opt.integrator == mj.mjtIntegrator.mjINT_IMPLICITFAST,
          "integrator")
    m.body_mass[leaf] *= env["mass_scale"]
    m.body_inertia[leaf] *= env["mass_scale"]
    mj.mj_setConst(m, mj.MjData(m))
    m.dof_frictionloss[vid] = env["friction_Nm"]
    m.dof_damping[vid] = env["damping_Nms"]
    check(abs(m.dof_M0[vid] - inertia) < 1e-9, "inertia mismatch")
    return cfg, m


def release(m, cfg, torque):
    # Retain the robot and collision handling. Park it in its actual P6 initial pose.
    d = mj.MjData(m)
    mj.mj_resetDataKeyframe(m, d, m.key("home").id)
    p = cfg["perturbation"]
    yaw = cfg["base_yaw_rad"]
    station = np.array(cfg["base_xyz_m"][:2])
    park = station - cfg["travel_m"] * np.array([np.cos(yaw), np.sin(yaw)])
    d.qpos[:2] = park + [p["dx"], p["dy"]]
    a = (yaw + np.deg2rad(p["yaw"])) / 2.
    d.qpos[3:7] = [np.cos(a), 0., 0., np.sin(a)]
    hinge = m.joint("door_single_hinge")
    qi, vi = int(hinge.qposadr[0]), int(hinge.dofadr[0])
    d.qpos[qi] = np.deg2rad(cfg["target_angle_deg"])
    check(not np.any(d.qvel) and not np.any(d.qfrc_applied) and
          not np.any(d.xfrc_applied), "initial state")
    # Zero wheel-speed targets. Other robot servos hold home with bias compensation.
    j = m.actuator_trnid[:, 0]
    keep = np.array([not m.joint(k).name.endswith("_FOOT_JOINT") for k in j])
    home = d.qpos[m.jnt_qposadr[j[keep]]].copy()
    free_ids = m.jnt_dofadr[j[keep]]
    d.ctrl[:] = 0.
    mj.mj_forward(m, d)
    robot = m.body_rootid[m.geom_bodyid] == m.body("m1_base_link").id
    door = np.array([m.geom(k).name.startswith("door_single_") for k in range(m.ngeom)])
    check(np.all(door[m.geom_bodyid == m.body("door_single_leaf").id]), "leaf geoms")
    check(door[m.geom("door_single_back_handle_grip").id] and robot.any(), "contact masks")
    dt = m.opt.timestep
    n = round(cfg["post_hold_s"] / dt)
    desired = np.zeros(m.nv)
    desired[vi] = torque
    init = sha256(d.qpos.tobytes() + d.qvel.tobytes()).hexdigest()
    angle = [float(np.rad2deg(d.qpos[qi]))]
    contact_steps = 0
    other_door_contact_steps = 0
    for i in range(n + 1):
        if i < n:
            d.ctrl[keep] = home + d.qfrc_bias[free_ids] / m.actuator_gainprm[keep, 0]
            d.qfrc_applied[vi] = torque
            mj.mj_step(m, d)
            angle.append(float(np.rad2deg(d.qpos[qi])))
        else:
            # Solved contacts after mj_step refer to the start of each interval.
            # Also inspect the endpoint without advancing time.
            mj.mj_forward(m, d)
        a, b = d.contact.geom.T
        coupled = (robot[a] & door[b]) | (robot[b] & door[a])
        contact_steps += int(coupled.any())
        other_door_contact_steps += int(((door[a] | door[b]) & ~coupled).any())
        check(np.all(d.qfrc_applied == desired) and not np.any(d.xfrc_applied) and
              d.qfrc_actuator[vi] == 0, "extra applied force or hinge actuation")
    check(not contact_steps and not other_door_contact_steps, "door contact")
    check(not any(w.number for w in d.warning) and np.isfinite(angle).all() and
          math.isclose(d.time, cfg["post_hold_s"], abs_tol=1e-10), "integration")
    delta = np.abs(np.array(angle) - cfg["target_angle_deg"])
    bad = np.flatnonzero(delta > cfg["angle_tolerance_deg"])
    first = int(bad[0]) if bad.size else None
    return dict(initial_qv_sha256=init, hinge_applied_Nm=torque, steps=n,
                contact_checks=n+1, robot_door_contact_steps=contact_steps,
                other_door_contact_steps=other_door_contact_steps,
                hinge_actuator_peak_Nm=0., solver_warnings=0,
                first_out_ms=2*first if first is not None else None,
                bracket_deg=angle[first-1:first+1] if first is not None else None,
                max_abs_error_deg=float(delta.max()), final_deg=angle[-1],
                angle_every_250ms_deg=angle[::125], stayed_in_band=not bad.size)


def main(scene_dir, evidence):
    check(mj.__version__ == "3.3.0", "MuJoCo 3.3.0 required")
    sources = {s: digest(scene_dir / s) for s in
               ("scripts/p6_scene.py", "scripts/build_doors.py", "scripts/p4_fixed_door.py",
                "config/door.yaml", "config/p4_push.yaml", "config/p5.yaml",
                "config/p6_pull.yaml", "config/p6_push.yaml", "sim/scenes/assembly_preview.xml")}
    sys.path[:0] = [str(scene_dir / "scripts"), str(scene_dir)]
    import p6_scene
    check(Path(p6_scene.__file__).resolve().parents[1] == scene_dir, "P6 source")
    delivery = evidence / ("delivery" if (evidence / "delivery").is_dir() else "run")
    matrix = json.loads((delivery / "matrix.json").read_bytes())
    check(matrix["source"] == "696675071a0fd55460ecd0cbca2b81982a3df906f904727cebf7207bd2a1fbe2",
          "COORD revision")
    results = []
    for slot in range(40, 48):
        case_id = f"long_load-push25-{slot}-both-constant-GE"
        path = evidence / "receipts" / (case_id + ".json")
        r = json.loads(path.read_bytes())
        check(r["id"] == case_id and r["case"] in matrix["jobs"]["long_load"], case_id)
        env = r["case"]["env"]
        check(env["slot"] == slot and r["applied_peak_Nm"] == env["torque_Nm"], "load")
        cfg, m = build_model(p6_scene, env, r["hinge_inertia"])
        passive = release(m, cfg, 0.)
        constant = release(m, cfg, -env["torque_Nm"])
        check(passive["initial_qv_sha256"] == constant["initial_qv_sha256"], "paired initial state")
        results.append(dict(slot=slot, source=case_id, receipt_sha256=digest(path),
                            inertia_kg_m2=r["hinge_inertia"], friction_Nm=env["friction_Nm"],
                            damping_Nms=env["damping_Nms"], unloaded=passive, constant=constant))
    out = dict(name="P6 passive-door hold from rest", mujoco=mj.__version__, numpy=np.__version__,
               dt_s=.002, duration_s=3, goal_deg=25., tolerance_deg=2.,
               source_sha256=sources, script_sha256=digest(Path(__file__)),
               matrix_source=matrix["source"], results=results)
    print(json.dumps(out, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", required=True, type=Path)
    parser.add_argument("--evidence", required=True, type=Path)
    args = parser.parse_args()
    main(args.scene.resolve(), args.evidence.resolve())
