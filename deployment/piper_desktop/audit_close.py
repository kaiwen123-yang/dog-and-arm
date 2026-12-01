"""Independent window checks on a reported successful fixed-arm close."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def longest(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return int(np.max(edges[1::2]-edges[::2], initial=0))


def audit(run, inherited):
    run = Path(run)
    sim = json.loads((run / "simulation.json").read_bytes())
    result = json.loads((run / "judge.json").read_bytes())
    assert result["success"] and result["trace_sha256"] == sha(run / "physics.npz")
    assert sim["opening_terminal_sha256"] == sha(inherited)
    with np.load(run / "physics.npz", allow_pickle=False) as f:
        d = {k: f[k] for k in f.files}
    with np.load(run / "trajectory.npz", allow_pickle=False) as f:
        q, time, qvel = f["qpos"], f["time_s"], f["qvel"]
    with np.load(inherited, allow_pickle=False) as f:
        assert np.array_equal(q[0], f["qpos"]) and np.array_equal(qvel[0], f["qvel"])
    steps = len(d["time_s"])
    assert len(time) == sim["decision_count"] + 1 and steps == (len(q) - 1)*10
    assert np.allclose(time[:-1], d["time_s"][::10], rtol=0, atol=1.e-8)
    angle = d["hinge_deg"]
    assert np.allclose(np.rad2deg(q[:-1, 0]), angle[::10], rtol=0, atol=1.e-10)
    assert np.array_equal(q[:-1, 1:7], d["arm_q_rad"][::10])
    width = d["width_m"]
    assert np.allclose(q[:-1,7]-q[:-1,8], width[::10], rtol=0, atol=1.e-12)
    home_error = np.max(np.abs(d["arm_q_rad"] - d["arm_home_rad"]), axis=1)
    arm_speed = np.max(np.abs(d["arm_qvel_rad_s"]), axis=1)
    dist = d["tcp_handle_m"]
    detached = d["door_force_sum_n"] <= .01
    both = np.all(d["finger_normal_n"] > .01, axis=1)
    grip = both & (dist <= .005) & (width >= .012) & (width <= .035)
    closed = np.abs(angle) <= 2
    quiet = np.abs(d["hinge_velocity_rad_s"]) < .01
    stowed = home_error < .025
    stopped = arm_speed < .05
    opened = np.abs(angle-60.037640266859654) <= 2
    final = detached & (dist>=.08) & closed & quiet & stowed & stopped
    tests = [("reach_handle",30,dist<=.005), ("grasp",100,grip&opened), ("close",75,closed&both),
             ("hold",250,closed&grip&quiet), ("release",75,detached&(width>=.081)),
             ("retreat_arm",75,detached&(dist>=.08)), ("post_release_hold",1500,detached&(dist>=.08)&closed&quiet),
             ("stow",75,detached&stowed), ("final",1500,final)]
    assert len(tests) == len(result["events"])
    prior_end = 0
    windows = {}
    for (name, duration, mask), event in zip(tests, result["events"]):
        a,b = event["first_step"],event["end_step_exclusive"]
        assert name==event["phase"] and a>=prior_end and b-a == duration and mask[a:b].all(), name
        windows[name]=(a,b)
        prior_end=b
    assert final[windows["final"][0]:].all()
    assert abs(angle[0]-60.037640266859654)<.01 and (detached & stowed & quiet & stopped & (dist>=.08))[0]
    assert opened[:windows["grasp"][1]].all()
    grasp_held = slice(windows["grasp"][1],windows["hold"][1])
    held_force = float(np.max(d["net_door_n"][grasp_held]))
    held_distance = float(np.max(dist[grasp_held]))
    assert held_force<=6 and held_distance<=.005
    max_loss=longest(~both[grasp_held])*.002
    limits=d["actuator_limits"]
    sat=(d["actuator_force"] >= limits[:,1]*.98) | (d["actuator_force"] <= limits[:,0]*.98)
    max_sat=max(longest(sat[:,j]) for j in range(7))*.002
    assert max_loss < .15 and max_sat < .25
    assert np.max(d["unexpected_normal_n"]) <=.01 and np.all(d["finite_post_state"])
    assert np.max(d["solver_warnings"]) == 0 and np.min(d["arm_margin_rad"]) >= 0
    assert detached[windows["release"][1]:].all() and closed[windows["hold"][1]:].all()
    assert abs(np.rad2deg(q[-1,0]))<=2 and abs(qvel[-1,0])<.01
    assert np.max(np.abs(q[-1,1:7]-d["arm_home_rad"]))<.025 and np.max(np.abs(qvel[-1,1:7]))<.05
    print(json.dumps(dict(trajectory_sha256=sha(run/"trajectory.npz"), raw_physics_sha256=sha(run/"physics.npz"),
          inherited_terminal_sha256=sha(inherited), physics_steps=steps, decision_states=len(time),
          initial_qpos_qvel_match_opening_terminal=True, initial_deg=float(angle[0]),
          regrasp_verified_deg=float(angle[windows["grasp"][1]-1]),
          final_deg=float(np.rad2deg(q[-1,0])), maximum_net_door_force_grasped_n=held_force,
          maximum_tcp_handle_distance_grasped_m=held_distance,
          longest_bilateral_loss_grasped_s=max_loss, longest_actuator_saturation_s=max_sat,
          terminal_contiguous_verified_s=float((steps-windows["final"][0])*.002),
          recorded_final_interval_hinge_speed_rad_s=float(d["hinge_velocity_rad_s"][-1]),
          unexpected_contact_steps=int(np.sum(d["unexpected_normal_n"] > .01)),
          postrelease_contact_steps=int(np.sum(~detached[windows["release"][1]:])),
          independently_verified_event_windows=windows, measured_real_door_force_n=None),indent=2))


if __name__ == "__main__":
    audit(Path(sys.argv[1]), Path(sys.argv[2]))
