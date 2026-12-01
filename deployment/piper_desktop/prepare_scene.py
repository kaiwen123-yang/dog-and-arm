"""Build the rigid nominal fixture, check reference reachability and export only pregrasp."""
import argparse
import json
import os
import sys
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from build_assembly import numbers
from p4_fixed_door import ARM, IK
from p6_scene import build, settings


def rigid_model(xml_path, model, root_xyz, root_quat, table_size):
    xml = ET.parse(xml_path).getroot()
    xml.set("model", "PiperH-Desk-Hybrid-v1")
    world = xml.find("worldbody")
    chassis = world.find("body[@name='m1_base_link']")
    arm = chassis.find("body[@name='piper_base_link']")
    if arm is None:
        raise ValueError("Source Piper is not mounted directly to the registered root")
    base_from_root = model.body("piper_base_link")
    rotation = Rotation.from_quat(np.roll(root_quat, -1))
    xyz = root_xyz + rotation.apply(base_from_root.pos)
    orientation = rotation * Rotation.from_quat(np.roll(base_from_root.quat, -1))
    arm.set("pos", numbers(xyz))
    arm.set("quat", numbers(np.roll(orientation.as_quat(), 1)))
    world.remove(chassis)
    world.append(arm)
    ET.SubElement(world, "geom", name="desk_top", type="box",
                  pos=numbers(xyz - [0, 0, table_size[2]]), size=numbers(table_size),
                  quat=arm.get("quat"), rgba="0.32 0.37 0.41 1")
    for element in list(xml.find("actuator")):
        if not element.get("joint").startswith("piper_"):
            xml.find("actuator").remove(element)
    for element in list(xml.find("asset")):
        if element.tag == "mesh" and element.get("name").startswith("m1_"):
            xml.find("asset").remove(element)
        elif element.get("file"):
            mesh = ROOT / "sim/scenes" / element.get("file")
            element.set("file", Path(os.path.relpath(mesh, xml_path.parent)).as_posix())
    xml.remove(xml.find("keyframe"))
    sensors = xml.find("sensor")
    if sensors is not None:
        xml.remove(sensors)
    ET.indent(xml, space="  ")
    xml_path.write_text(ET.tostring(xml, encoding="unicode")+"\n", encoding="utf-8")
    fixed = mj.MjModel.from_xml_path(str(xml_path))
    hinge = fixed.joint("door_single_hinge").id
    if (fixed.njnt, fixed.nv, fixed.nu, fixed.neq) != (9, 9, 7, 1) or hinge in fixed.actuator_trnid[:, 0]:
        raise ValueError("Expected fixed six-axis arm, two coupled fingers and one passive door")
    return fixed


def prepare(path, out):
    conf = yaml.safe_load((ROOT / "config/piper_desktop_nx.yaml").read_text(encoding="utf8"))["simulation"]
    meta = json.loads((path / "metadata.json").read_text())
    if meta["episode_id"] != conf["reference"] or not (meta["success"] and meta["held_action_replay"]):
        raise ValueError("Expected the registered successful pull reference")
    q0 = np.load(path / "qpos.npy", mmap_mode="r")
    phase = np.load(path / "phase.npy")
    pre = np.flatnonzero(phase == meta["phases"].index(conf["prefix_phase"]))
    if not len(pre) or np.any(np.diff(pre) != 1):
        raise ValueError("Missing contiguous pregrasp")
    out.mkdir(parents=True, exist_ok=False)
    cfg = settings("mobile", 1)
    xml_path = out / "fixture.xml"
    source = build(cfg, scene_path=xml_path)
    data = mj.MjData(source)
    xyz = q0[pre[0], :3].copy()
    # Fixture is level; keep parking yaw and actual parking translation.
    yaw = Rotation.from_quat(np.roll(q0[pre[0], 3:7], -1)).as_euler("xyz")[2]
    quat = np.array([np.cos(yaw/2), 0., 0., np.sin(yaw/2)])
    model = rigid_model(xml_path, source, xyz, quat, np.asarray(conf["table_half_extent_m"]))
    ik = IK(model)
    home = source.key("home").qpos.copy()
    arm_idx = np.array([source.joint(n).qposadr.item() for n in ARM])
    site = source.site("p4_grasp").id
    samples = {}
    ref_q, gains = [], []
    hand = model.body("piper_base_link")
    for name in meta["phases"][meta["phases"].index("pregrasp"):meta["phases"].index("retreat_base")]:
        indices = np.flatnonzero(phase == meta["phases"].index(name))
        if name != conf["prefix_phase"]:
            # Independent static poses sample later phases; do not make or execute a full motion.
            indices = np.unique(np.linspace(indices[0], indices[-1], 11, dtype=int))
        errors, rotations, clearances = [], [], []
        for i in indices:
            data.qpos[:] = q0[i]
            mj.mj_forward(source, data)
            target = data.site_xpos[site]
            angles, dist, rot = ik.solve(target, data.site_xmat[site].reshape(3, 3), q0[i, arm_idx])
            errors.append(dist)
            rotations.append(rot)
            if name == conf["prefix_phase"]:
                q = home.copy()
                q[:3], q[3:7], q[arm_idx], q[-1] = xyz, quat, angles, q0[i, -1]
                width = q0[i, -3] - q0[i, -2]
                q[-3:-1] = [width/2, -width/2]
                ref_q.append(q)
                jpos, jrot = (np.zeros((3, model.nv)) for _ in range(2))
                mj.mj_jacSite(model, ik.d, jpos, jrot, ik.site)
                j = np.vstack([jpos[:, ik.v], .12*jrot[:, ik.v]])
                gate = np.clip(np.linalg.norm(angles - home[arm_idx])/.25, 0., 1.)
                gains.append(gate*np.linalg.solve(j.T@j+np.eye(6)*.01**2, jpos[:, ik.v].T))
            clearances.append(np.linalg.norm(target-data.site_xpos[source.site("door_single_front_handle").id]))
        samples[name] = dict(pose_count=len(indices), max_tcp_error_m=max(errors),
                             max_rotation_error_rad=max(rotations), min_source_tcp_handle_distance_m=min(clearances))
    if (samples["pregrasp"]["max_tcp_error_m"] > conf["prefix_position_tolerance_m"] or
            samples["pregrasp"]["max_rotation_error_rad"] > conf["prefix_rotation_tolerance_rad"]):
        raise ValueError(f"Unreachable nominal pregrasp: {samples['pregrasp']}")
    ref_q = np.asarray(ref_q)
    v = np.zeros((len(ref_q), source.nv))
    # Recompute velocities on the adapted reference's 20 ms clock, with a terminal one-sided difference.
    v[:, 6:] = np.gradient(ref_q[:, 7:], .02, axis=0)
    gain = np.asarray(gains)
    np.savez(out/"pregrasp.npz", qpos=ref_q, qvel=v, arm_gain=gain)
    d = mj.MjData(model)
    mj.mj_forward(model, d)
    transform = Rotation.from_quat(np.roll(hand.quat, -1)).inv()
    def pose_in_base(position, orientation):
        matrix = np.eye(4)
        matrix[:3, :3] = transform.as_matrix() @ orientation.reshape(3, 3)
        matrix[:3, 3] = transform.apply(position - hand.pos)
        return matrix.tolist()

    leaf = d.body("door_single_leaf")
    handle = d.site("door_single_front_handle")
    hinge_id = model.joint("door_single_hinge").dofadr.item()
    report = dict(scope="nominal rigid level fixture, static FK/IK only; no hardware geometry measurement",
                  source_reference=meta["episode_id"], source_pregrasp_frames=[int(pre[0]), int(pre[-1])],
                  mujoco=mj.__version__, joints=model.njnt, actuators=model.nu, passive_hinge=True,
                  virtual_root_xyz=xyz.tolist(), virtual_root_quat_wxyz=quat.tolist(),
                  source_root_to_piper_xyz=source.body("piper_base_link").pos.tolist(),
                  source_root_to_piper_quat_wxyz=source.body("piper_base_link").quat.tolist(),
                  fixture_base_xyz=hand.pos.tolist(), fixture_base_quat_wxyz=hand.quat.tolist(),
                  piper_T_closed_leaf_at_hinge=pose_in_base(leaf.xpos, leaf.xmat),
                  piper_T_closed_handle=pose_in_base(handle.xpos, handle.xmat),
                  hinge_damping_Nm_s_rad=float(model.dof_damping[hinge_id]),
                  hinge_frictionloss_Nm=float(model.dof_frictionloss[hinge_id]),
                  handle_diameter_m=2*float(model.geom("door_single_front_handle_grip").size[0]),
                  table_half_extent_m=conf["table_half_extent_m"], measured_on_hardware=False,
                  arm_gain_peak=float(np.abs(gain).max()), fixed_root_delta_m=0.0,
                  static_pose_reachability=samples)
    (out/"geometry.json").write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps(report))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reference", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    prepare(args.reference, args.output)
