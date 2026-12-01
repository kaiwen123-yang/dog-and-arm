"""Measure solved fixed-arm physics and independently judge a continuous opening."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

RULES = Path(__file__).resolve().parents[2] / "config/piper_desktop_open_judge.json"
ARM = tuple(f"piper_joint{i}" for i in range(1, 7))
FINGERS = ("piper_gripper_joint1", "piper_gripper_joint2")


class DeskTrace:
    """Call record immediately after each mj_step, before any mj_forward/next step."""
    def __init__(self, model, home_rad, side="front"):
        import mujoco as mj

        self.mj, self.m = mj, model
        self.dt = float(model.opt.timestep)
        self.home = np.asarray(home_rad, float).copy()
        if self.home.shape != (6,) or not np.all(np.isfinite(self.home)):
            raise ValueError("A registered, finite six-axis home is required")
        if side != "front" or not math.isclose(self.dt, .002, abs_tol=1e-12):
            raise ValueError("This registration is for the front bar and 2 ms physics")
        self.hinge = model.joint("door_single_hinge")
        if (model.nq, model.nv, model.nu) != (9, 9, 7) or self.hinge.id in model.actuator_trnid[:, 0]:
            raise ValueError("Expected the fixed six-axis Piper, coupled fingers and a passive door")
        self.qids = np.asarray([model.joint(n).qposadr.item() for n in ARM])
        self.vids = np.asarray([model.joint(n).dofadr.item() for n in ARM])
        self.fq = [model.joint(n).qposadr.item() for n in FINGERS]
        self.limits = model.jnt_range[[model.joint(n).id for n in ARM]].copy()
        self.force_limits = model.actuator_forcerange.copy()
        self.tcp = model.site("p4_grasp").id
        self.handle = model.site(f"door_single_{side}_handle").id
        self.rod = model.geom(f"door_single_{side}_handle_grip").id
        self.fingers = {model.body(f"piper_gripper_link{i+1}").id: i for i in range(2)}
        self.names = [model.geom(i).name for i in range(model.ngeom)]
        self.robot = [model.body(b).name.startswith("piper_") for b in model.geom_bodyid]
        self.door = [n.startswith("door_single_") for n in self.names]
        self.table = model.geom("desk_top").id
        self.base = model.body("piper_base_link").id
        self.samples = []
        self.force = np.empty(6)

    def record(self, data, q_start, v_start):
        m = self.m
        normal = np.zeros(2)
        net = np.zeros(3)
        total, wrong, wrong_pair = 0., 0., (-1, -1)
        for k, c in enumerate(data.contact):
            if c.efc_address < 0:
                continue
            self.mj.mj_contactForce(m, data, k, self.force)
            fn = self.force[0]
            if fn <= 0:
                continue
            g1, g2 = map(int, c.geom)
            rg, other = (g1, g2) if self.robot[g1] else (g2, g1)
            robot = self.robot[rg]
            expected = not robot
            if robot and self.door[other]:
                f = self.force[:3] @ c.frame.reshape(3, 3)
                net += -f if rg == g1 else f
                total += np.linalg.norm(f)
                finger = self.fingers.get(m.geom_bodyid[rg])
                if other == self.rod and finger is not None:
                    normal[finger] += fn
                    expected = True
            elif robot and other == self.table and m.geom_bodyid[rg] == self.base:
                expected = True  # static mounting interface
            elif not robot and self.table in (g1, g2) and (self.door[g1] or self.door[g2]):
                expected = False
            if not expected and fn > wrong:
                wrong, wrong_pair = float(fn), (g1, g2)
        post_q = data.qpos[self.qids]
        pre_q = q_start[self.qids]
        margin = min(np.min(np.minimum(q-self.limits[:, 0], self.limits[:, 1]-q)) for q in (pre_q, post_q))
        clear = np.linalg.norm(data.site_xpos[self.tcp] - data.site_xpos[self.handle])
        self.samples.append((
            data.time - self.dt, np.rad2deg(q_start[self.hinge.qposadr.item()]), v_start[self.hinge.dofadr.item()],
            q_start[self.fq[0]]-q_start[self.fq[1]], clear, pre_q, v_start[self.vids], normal,
            np.linalg.norm(net), total, wrong, wrong_pair, data.actuator_force.copy(), margin,
            int(np.sum(data.warning.number)), bool(np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all()),
        ))

    def save(self, path):
        if not self.samples:
            raise ValueError("No integrated samples")
        names = ("time_s", "hinge_deg", "hinge_velocity_rad_s", "width_m", "tcp_handle_m",
                 "arm_q_rad", "arm_qvel_rad_s", "finger_normal_n", "net_door_n", "door_force_sum_n",
                 "unexpected_normal_n", "unexpected_pair", "actuator_force", "arm_margin_rad",
                 "solver_warnings", "finite_post_state")
        arrays = {k: np.asarray(v) for k,v in zip(names, zip(*self.samples))}
        np.savez_compressed(path, **arrays, arm_home_rad=self.home, actuator_limits=self.force_limits,
                            geom_names=np.asarray(self.names), dt_s=self.dt)


def score(trace, *, target_deg=None, phase_rate=1.):
    return _score(trace, RULES, target_deg=target_deg, phase_rate=phase_rate)


def _score(trace, rules_path, *, target_deg, phase_rate):
    cfg = json.loads(rules_path.read_text())
    closing = cfg.get("operation") == "close"
    moving_phase = "close" if closing else "open"
    goal = cfg["target_deg"] if target_deg is None else float(target_deg)
    if not 0 < phase_rate <= 1:
        raise ValueError("Require 0 < reference rate <= 1")
    if closing and goal != cfg["closed_deg"]:
        raise ValueError("The registered closing target is the closed door angle")
    if not closing and not 2 * cfg["angle_tol_deg"] < goal <= 110:
        raise ValueError("Require a distinct positive opening goal and 0 < reference rate <= 1")
    t = np.asarray(trace["time_s"])
    n = len(t)
    dt = cfg["dt_s"]
    if (t.shape != (n,) or n == 0 or not np.isfinite(t).all() or abs(t[0]) > 1e-8
            or not np.isclose(trace["dt_s"], dt, rtol=0, atol=1e-12)
            or not np.allclose(np.diff(t), dt, rtol=0, atol=1e-8)):
        raise ValueError("Expected an uninterrupted 2 ms trace from time zero")

    def values(name, *dims):
        v = np.asarray(trace[name])
        if v.shape != (n, *dims):
            raise ValueError(f"Invalid shape for {name}: {v.shape}")
        return v

    angle, speed, jaw, distance = [values(k) for k in ("hinge_deg", "hinge_velocity_rad_s", "width_m", "tcp_handle_m")]
    q, v = values("arm_q_rad", 6), values("arm_qvel_rad_s", 6)
    home = np.asarray(trace["arm_home_rad"])
    forces = values("actuator_force", 7)
    limits = np.asarray(trace["actuator_limits"])
    if (home.shape != (6,) or limits.shape != (7,2) or not np.isfinite(home).all()
            or not np.isfinite(limits).all() or (limits[:,0] >= 0).any() or (limits[:,1] <= 0).any()):
        raise ValueError("Missing home or finite signed actuator limits")
    normals = values("finger_normal_n", 2)
    net, total, wrong = [values(k) for k in ("net_door_n", "door_force_sum_n", "unexpected_normal_n")]
    wrong_pairs = values("unexpected_pair", 2)
    margin, warn, finite_post = [values(k) for k in ("arm_margin_rad", "solver_warnings", "finite_post_state")]
    finite = np.all(np.isfinite(np.column_stack((angle,speed,jaw,distance,q,v,forces,normals,net,total,wrong,margin,warn))),axis=1) & finite_post
    reached = np.abs(angle-goal) <= cfg["angle_tol_deg"]
    quiet = np.abs(speed) < cfg["door_quiet_rad_s"]
    start_deg = cfg["initial_angle_deg"] if closing else cfg["closed_deg"]
    at_start = np.abs(angle-start_deg) <= cfg["angle_tol_deg"]
    both = (normals > cfg["contact_n"]).all(axis=1)
    detached = total <= cfg["contact_n"]
    near = distance <= cfg["tcp_tol_m"]
    grip = both & near & (jaw >= cfg["grasp_width_min_m"]) & (jaw <= cfg["grasp_width_max_m"])
    clear = distance >= cfg["retreat_min_m"]
    stowed = np.max(abs(q-home),axis=1) < cfg["stow_error_rad"]
    stopped = np.max(abs(v),axis=1) < cfg["stow_speed_rad_s"]
    final = detached & clear & reached & quiet & stowed & stopped
    saturated = (forces >= limits[:,1]*cfg["sat_fraction"]) | (forces <= limits[:,0]*cfg["sat_fraction"])
    conditions = {"reach_handle": near, "grasp": grip & at_start, moving_phase: reached & both,
                  "hold": reached & grip & quiet, "release": detached & (jaw >= cfg["release_min_m"]),
                  "retreat_arm": detached & clear, "post_release_hold": detached & reached & quiet & clear,
                  "stow": detached & stowed, "final": final}
    phases = list(cfg["dwell_s"])
    events = []
    phase_i = ready = lost = start = 0
    sat_steps = np.zeros(7, dtype=int)
    failure = None
    def measurement(value):
        return float(value) if np.isfinite(value) else None

    def failure_at(reason, i, phase):
        return {
            "reason": reason, "phase": phase, "step": int(i), "time_s": float(t[i]),
            "hinge_deg": measurement(angle[i]), "tcp_handle_m": measurement(distance[i]),
            "jaw_m": measurement(jaw[i]), "finger_normal_n": [measurement(x) for x in normals[i]],
            "net_door_n": measurement(net[i]), "door_force_sum_n": measurement(total[i]),
            "arm_margin_rad": measurement(margin[i]),
        }

    for i in range(n):
        tail = phase_i == len(phases)
        phase = "completed_tail" if tail else phases[phase_i]
        sat_steps = (sat_steps+1)*saturated[i]
        gripping = phase in (moving_phase,"hold")
        lost = lost + 1 if gripping and not both[i] else 0
        reason = None
        if not finite[i] or warn[i]:
            reason = "nonfinite_or_solver_warning"
        elif margin[i] < 0:
            reason = "joint_limit"
        elif wrong[i] > cfg["contact_n"]:
            ids = wrong_pairs[i]
            reason = "unexpected_contact:" + ",".join(str(trace["geom_names"][j]) for j in ids)
        elif closing and i == 0 and (abs(angle[i]-start_deg) > cfg["initial_angle_tol_deg"]
                or not (detached[i] and clear[i] and quiet[i] and stowed[i] and stopped[i])):
            reason = "initial_state_not_open_detached_clear_stowed_and_quiet"
        elif not closing and i == 0 and (not at_start[i] or not detached[i] or near[i]):
            reason = "initial_state_not_closed_detached_outside_grasp"
        elif closing and phase in ("reach_handle", "grasp") and not at_start[i]:
            reason = "door_left_registered_opening_before_confirmed_regrasp"
        elif sat_steps.max()*dt >= cfg["sat_s"]:
            reason = f"persistent_saturation:actuator_{int(np.argmax(sat_steps))}"
        elif lost*dt >= cfg["loss_s"]:
            reason = "lost_bilateral_grip"
        elif gripping and (not near[i] or net[i] > cfg["max_net_force_n"]):
            reason = "grasp_position_or_net_force_exceeded"
        elif phase_i > phases.index("release") and not detached[i]:
            reason = "renewed_door_contact_after_release"
        elif phase_i > phases.index("hold") and not reached[i]:
            reason = "door_left_target_after_hold"
        elif tail and not final[i]:
            reason = "lost_final_state_in_recorded_tail"
        if reason:
            failure = failure_at(reason,i,phase)
            break
        if tail:
            continue
        ready = ready+1 if conditions[phase][i] else 0
        if ready*dt + 1e-12 >= cfg["dwell_s"][phase]:
            events.append({"phase":phase,"first_step":i-ready+1,"end_step_exclusive":i+1,
                           "end_time_s":float(t[i]+dt),"continuous_s":ready*dt,"hinge_deg":float(angle[i]),
                           "width_m":float(jaw[i]),"tcp_handle_m":float(distance[i])})
            phase_i += 1
            ready, start = 0, i+1
        elif (i-start+1)*dt + 1e-12 >= cfg["timeout_reference_s"][phase]/phase_rate:
            failure = failure_at("phase_timeout",i,phase)
            break
    if failure is None and phase_i < len(phases):
        failure = failure_at("trace_ended_before_phase_completed",n-1,phases[phase_i])
    result = {"criterion":cfg["id"],"criteria_sha256":hashlib.sha256(rules_path.read_bytes()).hexdigest(),
            "domain":"fixed-arm simulation","target_deg":goal,"phase_rate":phase_rate,"success":failure is None,
            "failure":failure,"events":events,"registered_physics_steps":n,"scored_through_step":i,
            "bilateral_steps_entire_trace":int(both.sum()),"unexpected_steps_entire_trace":int((wrong>cfg["contact_n"]).sum()),
            "max_angle_deg":float(np.max(angle)) if np.isfinite(angle).all() else None,
            "final_angle_deg":float(angle[-1]) if np.isfinite(angle[-1]) else None,"real_door_force_n":None}
    if closing:
        result.update(operation="close", registered_initial_angle_deg=start_deg, initial_angle_deg=measurement(angle[0]),
                      min_angle_deg=measurement(np.min(angle)), final_closed_error_deg=measurement(abs(angle[-1]-goal)))
    return result


def main(scoring=score, description=__doc__):
    p=argparse.ArgumentParser(description=description)
    p.add_argument("trace", type=Path)
    p.add_argument("--target-deg", type=float)
    p.add_argument("--phase-rate", type=float, default=1.)
    p.add_argument("--output", type=Path)
    a=p.parse_args()
    with np.load(a.trace,allow_pickle=False) as trace:
        result=scoring(trace,target_deg=a.target_deg,phase_rate=a.phase_rate)
    result["trace_sha256"]=hashlib.sha256(a.trace.read_bytes()).hexdigest()
    report=json.dumps(result,indent=2,allow_nan=False)+"\n"
    if a.output:
        a.output.write_text(report,encoding="utf8")
    print(report)


if __name__ == "__main__":
    main()
