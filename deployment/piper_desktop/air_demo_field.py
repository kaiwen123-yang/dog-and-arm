"""Verify the air-demo release. Physical execution is restricted to the registered short plan."""
import argparse
from collections import deque
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import io
import json
import math
from pathlib import Path
import signal
import sys
import time

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
RELEASE = ROOT / "results/piper_desktop/air_demo_20261202"
RELEASE_SHA256 = '1cacedde7f676a8ded66069294b1f9415cf8df0cd09b2e7374f6b318b912f068'
FIELD = Path.home() / "projects/pi-piper"
MOTION_LOCK = Path("/tmp/dog_and_arm_piper_motion.lock")
WIDTH = "piper_h_sdk_width_m_v1"
# Installed, inspected field entrypoints; positional limits are also read back in execute mode.
FIELD_DIGESTS = {
    "source/tasks/piper_real_single_v1/demo_io.py": "0714de1f8c2f80156bc598b3c31f68a72b30a06b57aa1fc1107899dd88becf52",
    "source/tasks/piper_real_single_v1/width_contract.py": "a0ab6f6f6017e8a61f782e7edba3c6730103d5ca6a019d177a631f9da9c18964",
    "hardware/piper_oscbf/device.py": "f8b83448a4c2f0d06455709f378c5dbb520973f5fd2c19b8ae84d8087051eb66",
    "hardware/h0_operator_motion.py": "cc28dc232d27804d4764bb242bd72e9df650415faf7419f5c08ebc4fe4395128",
    "field_policy.py": "5b9d3c3935142828e4f7e8b3ef1361d895bc9bd518139a1ce32b5b50a00fcb11",
}
CTRL_PERIOD = .020
JOINT_RANGES = np.deg2rad([[-150,150], [0,180], [-170,0], [-135,135], [-89.5,89.5], [-170,170]])
POSE_TOL = np.deg2rad(.35)
TRACK_TOL = np.deg2rad(1.25)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def verify_series(t, u, anchor):
    if t.ndim != 1 or len(t) < 2 or u.shape != (len(t),7) or not np.isfinite(u).all() or not np.isfinite(t).all():
        raise ValueError("Invalid target7/time_s arrays")
    if t[0] != 0 or not np.allclose(np.diff(t), CTRL_PERIOD, rtol=0, atol=1e-8):
        raise ValueError("The registered plan needs an uninterrupted 20 ms clock")
    if not np.allclose(anchor,u[0],rtol=0,atol=1e-7):
        raise ValueError("Plan does not start at its recorded initial feedback")
    if np.any(u[:,:6] < JOINT_RANGES[:,0]) or np.any(u[:,:6] > JOINT_RANGES[:,1]) or np.any(abs(u[:,4]) > np.deg2rad(65)+1e-7):
        raise ValueError("Plan exceeds the registered arm envelope")
    if np.any(u[:,6] < .015) or np.any(u[:,6] > .040):
        raise ValueError("Plan exceeds the native full-width contract [15,40] mm")
    vel = np.diff(u, axis=0)/np.diff(t)[:,None]
    acc = np.diff(vel, axis=0)/np.diff(t[:-1])[:,None]
    if (np.max(abs(vel[:,:6])) > np.deg2rad(12.01) or np.max(abs(vel[:,6])) > .00601
            or (len(acc) and (np.max(abs(acc[:,:6])) > np.deg2rad(24.10) or np.max(abs(acc[:,6])) > .0151))):
        raise ValueError("Plan exceeds registered velocity or acceleration bounds")


def check_measured_start(measured, targets, t):
    # The verified acceleration envelope also covers departure from a measured hold.
    seq = np.vstack([measured, measured, targets[1:3]])
    synthetic_times = np.r_[0.,t[:3]+CTRL_PERIOD]
    verify_series(synthetic_times,seq,measured)


def load_release():
    data = (RELEASE/"air_field_release.json").read_bytes()
    if sha(data) != RELEASE_SHA256:
        raise ValueError("Unregistered release manifest")
    manifest = json.loads(data)
    def verified(name):
        blob = (RELEASE/name).read_bytes()
        if sha(blob) != manifest["files"][name]:
            raise ValueError(f"Release digest mismatch: {name}")
        return blob
    scene_sha = sha(verified("scene.xml"))
    anchor_receipt = json.loads(verified("initial.json"))
    anchor = np.array([*anchor_receipt["joints_rad"],anchor_receipt["width_m"]],float)
    if anchor.shape != (7,) or not np.isfinite(anchor).all():
        raise ValueError("Invalid initial measurement")
    short = None
    for mode in ("full","short"):
        sim = json.loads(verified(f"{mode}/simulation.json"))
        admission = json.loads(verified(f"{mode}/admission.json"))
        plan = verified(f"{mode}/plan.npz")
        if (sim.get("success") is not True or sim["mode"] != mode or sim["plan_sha256"] != sha(plan)
                or sim["scene_sha256"] != scene_sha or sim["initial_sha256"] != manifest["files"]["initial.json"]
                or not sim["criteria"] or not all(x is True for x in sim["criteria"].values())
                or admission["source_cycle_sha256"] != manifest["source_cycle_sha256"]
                or admission["initial_sha256"] != sim["initial_sha256"] or admission["plan_sha256"] != sha(plan)
                or admission["flavor"] != mode):
            raise ValueError(f"Missing matched, successful {mode} simulation")
        with np.load(io.BytesIO(plan),allow_pickle=False) as z:
            t, u = np.asarray(z["time_s"],float), np.asarray(z["target7"],float)
        verify_series(t,u,anchor)
        if mode == "short":
            short = (t,u)
    return manifest, anchor, short


def pose_ok(x, goal, angle_tol, width_tol):
    return (x.shape == (7,) and np.isfinite(x).all() and
            np.max(abs(x[:6]-goal[:6])) <= angle_tol and abs(x[6]-goal[6]) <= width_tol)


@dataclass
class Reading:
    target: np.ndarray
    stamp: float
    settled: bool


def checked_read(dev, clock):
    row = dev.read()
    age = clock.monotonic()-row.stamp
    if row.target.shape != (7,) or not np.isfinite(row.target).all() or not 0 <= age <= .040:
        raise RuntimeError("Missing, stale or invalid measured joint/width feedback")
    return row


def stationary_start(dev, anchor, clock, cancel):
    samples = []
    for _ in range(26):
        cancel()
        row = checked_read(dev,clock)
        if not row.settled or not pose_ok(row.target,anchor,POSE_TOL,.001):
            raise RuntimeError("Live start is not stationary at the registered initial pose")
        if not .015 <= row.target[6] <= .040:
            raise RuntimeError("Measured start width lies outside the field sender contract")
        samples.append(row.target.copy())
        clock.sleep(.020)
    if np.max(np.ptp(samples,axis=0)[:6]) > np.deg2rad(.10) or np.ptp(samples,axis=0)[6] > .0005:
        raise RuntimeError("Live pose moved during start confirmation")
    return samples[-1]


def execute_stream(dev, t, targets, anchor, record, *, clock=time, cancel=lambda: None):
    """Only called under the shared lock after on-site confirmation; no catch-up playback."""
    _, sealed_anchor, (sealed_t, sealed_u) = load_release()
    if not (np.array_equal(anchor,sealed_anchor) and np.array_equal(t,sealed_t)
            and np.array_equal(targets,sealed_u)):
        raise ValueError("Only the sealed short target series can be dispatched")
    lo, hi, vmax = dev.limits()
    speed = np.max(abs(np.diff(targets[:,:6],axis=0)/np.diff(t)[:,None]),axis=0)
    if (lo.shape != (6,) or hi.shape != (6,) or vmax.shape != (6,)
            or not np.isfinite([lo,hi,vmax]).all() or (lo>=hi).any() or (vmax<=0).any()
            or (speed>vmax).any() or (targets[:,:6]<lo).any() or (targets[:,:6]>hi).any()):
        raise ValueError("Short trajectory exceeds fresh controller limit replies")
    latest = stationary_start(dev,anchor,clock,cancel)
    if (latest[:6]<lo).any() or (latest[:6]>hi).any():
        raise ValueError("Measured present pose outside current controller limits")
    check_measured_start(latest,targets,t)
    armed = False
    try:
        cancel()
        dev.mode(5)
        # Read again after the mode transaction; the first setpoint is measured position.
        row = checked_read(dev,clock)
        if not row.settled or not pose_ok(row.target,latest,POSE_TOL,.001) or not pose_ok(row.target,anchor,POSE_TOL,.001):
            raise RuntimeError("Pose changed before the first measured setpoint")
        previous = row.target.copy()
        if not .015 <= previous[6] <= .040:
            raise RuntimeError("Measured width no longer permits an initial hold")
        check_measured_start(previous,targets,t)
        cancel()
        armed = True
        dev.arm(previous[:6],"initial_measured_hold")
        cancel()
        row = checked_read(dev,clock)
        if not pose_ok(row.target,previous,POSE_TOL,.001):
            raise RuntimeError("Pose changed during the measured hold")
        dev.width(round(float(previous[6]),6),"initial_measured_hold")
        start = clock.monotonic()
        record.append([0, start, row.stamp, row.target.tolist(), previous.tolist()])
        last_dispatch = start
        for i in range(1,len(t)):
            due = max(start+t[i],last_dispatch+CTRL_PERIOD)
            clock.sleep(max(0.,due-clock.monotonic()))
            cancel()
            row = checked_read(dev,clock)
            if clock.monotonic()-due >= CTRL_PERIOD:
                raise RuntimeError("Missed a complete control period")
            if not pose_ok(row.target,previous,TRACK_TOL,.003):
                raise RuntimeError("Joint or width tracking error exceeded its limit")
            target = targets[i]
            if i == 1:
                check_measured_start(row.target,targets,t)
            cancel()
            last_dispatch = clock.monotonic()
            if last_dispatch-due >= CTRL_PERIOD:
                raise RuntimeError("Missed the dispatch deadline")
            dev.arm(target[:6],f"short_{i}")
            if round(float(target[6])*1e6) != round(float(previous[6])*1e6):
                cancel()
                newer = checked_read(dev,clock)
                if clock.monotonic()-due >= CTRL_PERIOD or not pose_ok(newer.target,previous,TRACK_TOL,.003):
                    raise RuntimeError("Control deadline or tracking fault before gripper command")
                dev.width(round(float(target[6]),6),f"short_{i}")
            previous = target
            record.append([i,clock.monotonic(),row.stamp,row.target.tolist(),target.tolist()])
            if clock.monotonic()-due >= CTRL_PERIOD:
                raise RuntimeError("Submission overran its control period")
        deadline = clock.monotonic()+2.
        quiet_since = None
        while clock.monotonic()<deadline:
            cancel()
            row = checked_read(dev,clock)
            if not pose_ok(row.target,previous,TRACK_TOL,.003):
                raise RuntimeError("Final feedback departed from registered endpoint")
            quiet = row.settled and pose_ok(row.target,previous,np.deg2rad(.5),.0015)
            quiet_since = (quiet_since if quiet_since is not None else clock.monotonic()) if quiet else None
            if quiet_since is not None and clock.monotonic()-quiet_since >= .5:
                break
            clock.sleep(.02)
        else:
            raise RuntimeError("Final measured arrival was not confirmed")
    except BaseException:
        if armed:
            try:
                dev.abort_hold(clock)
            except Exception as exc:
                dev.hold_note = f"Physical stop required: {exc}"
        raise


class FieldDevice:
    def __init__(self, stack, streams):
        from .feedback import PassiveFeedback
        for name,want in FIELD_DIGESTS.items():
            if sha((FIELD/name).read_bytes()) != want:
                raise RuntimeError(f"Field implementation changed: {name}")
        sys.path.insert(0,str(FIELD/"source/tasks/piper_real_single_v1"))
        import demo_io
        self.io = demo_io
        self.passive = stack.enter_context(PassiveFeedback(max_age_ms=40))
        device = self.device = demo_io.PiperDevice()
        device.feedback,device.driver_feedback = deque(maxlen=256),deque(maxlen=256)
        self.grip = device.robot.init_effector("agx_gripper")
        self.rx = demo_io.Feedback(io.StringIO(),write_samples=False)
        device.robot.get_context().register_parser_packet_fun(self.rx.packet)
        stack.callback(device.disconnect)
        device.connect()
        self.sender = demo_io.Sender(device,self.grip,streams["tx.csv"],streams["commands.jsonl"])
        self.hold_note = None

    def read(self):
        status = self.io.healthy(self.device,self.rx,self.grip)
        state = self.passive.sample()
        force = float(status["gripper"]["force"])
        if not math.isfinite(force) or (abs(force) > .45 and .017 < state.width_m < .036):
            raise RuntimeError("Unexpected gripper load in an empty-air demonstration")
        measured = np.asarray([*state.joints_rad,state.width_m])
        if (state.rx_overflow or not pose_ok(np.array([*status["q_rad"],status["width_m"]]),
                                             measured,np.deg2rad(.35),.001)):
            raise RuntimeError("SDK and independent passive feedback disagree or overflowed")
        return Reading(measured,min(state.joint_time_ns,state.width_time_ns)*1e-9,
                       int(status["arm"]["motion_status"])==0)

    def limits(self):
        rows = self.sender.limits()
        limits = np.array([row["usable"] for row in rows])
        return limits[:,0],limits[:,1],np.array([r["max_rad_s"] for r in rows])

    def mode(self, pct):
        self.sender.move_j_mode(pct,kind="air_demo_move_j")

    def arm(self, q, tag):
        self.sender.arm(q.tolist(),tag)

    def width(self, w, tag):
        self.sender.width(w,1.,tag,gripper_basis=WIDTH)

    def abort_hold(self, clock):
        # Stale/faulted feedback prevents any replacement target. No enable/home/disable/damping path.
        row = checked_read(self,clock)
        stamp = time.time()
        self.arm(row.target[:6],"abort_measured_hold")
        self.io.h0.observe_timeout_hold(self.device,row.target[:6].tolist(),sent_at=stamp)
        self.hold_note = "Fresh six-axis powered hold confirmed; inspect gripper and scene on site."


class PassiveStart:
    def __init__(self, receiver):
        self.receiver = receiver

    def read(self):
        state=self.receiver.sample()
        if state.rx_overflow:
            raise RuntimeError("Passive receiver dropped packets")
        return Reading(np.array([*state.joints_rad,state.width_m]),
                       min(state.joint_time_ns,state.width_time_ns)*1e-9,True)


def passive_rehearsal(t, targets, anchor):
    from .feedback import PassiveFeedback
    def counters(interface):
        net = Path("/sys/class/net")/interface/"statistics"
        return {k:int((net/k).read_text()) for k in ("tx_packets","rx_packets","rx_errors","rx_dropped","tx_errors")}
    with PassiveFeedback(max_age_ms=40) as rx:
        before = counters(rx.interface)
        first = stationary_start(PassiveStart(rx),anchor,time,lambda:None)
        check_measured_start(first,targets,t)
        group0, width0 = rx.group_count, rx.width_count
        rows = []
        stale = 0
        last = None
        origin = time.monotonic()
        for slot in t:
            due = origin+slot
            time.sleep(max(0.,due-time.monotonic()))
            wake = time.monotonic()
            try:
                state=rx.sample()
                last = [*state.joints_rad,state.width_m]
                age = state.age_ms
            except RuntimeError:
                stale += 1
                age = None
            rows.append((wake-origin,age,(time.monotonic()-due)*1000.))
        end = time.monotonic()
        after = counters(rx.interface)
        def summary(values):
            a=np.asarray(values)
            if not len(a): return None
            return {n:float(v) for n,v in zip(("p50","p95","p99","max"),np.percentile(a,[50,95,99,100]))}
        return {"source":"sealed short plan and passive SocketCAN reads; no SDK sender",
                "tracking_demonstrated":False,"planned_slots":len(t),"read_attempts":len(rows),
                "fresh_samples":len(rows)-stale,"stale_or_invalid_samples":stale,"duration_s":end-origin,
                "begin_monotonic_s":origin,"end_monotonic_s":end,"first_feedback7":first.tolist(),
                "last_feedback7":last,"complete_joint_groups":rx.group_count-group0,"width_frames":rx.width_count-width0,
                "decision_interval_ms":summary(np.diff([x[0] for x in rows])*1000),
                "feedback_age_ms":summary([x[1] for x in rows if x[1] is not None]),
                "deadline_elapsed_ms":summary([x[2] for x in rows]),
                "late_by_full_period":int(sum(x[2]>=1000*CTRL_PERIOD for x in rows)),
                "can_before":before,"can_after":after,"can_delta":{k:after[k]-v for k,v in before.items()}}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    modes=parser.add_mutually_exclusive_group()
    modes.add_argument("--passive-check",action="store_true",help="Compare live receive-only CAN pose with the registered start")
    modes.add_argument("--shadow-short",action="store_true",help="Read feedback at each real-time short-plan slot, with zero sender")
    modes.add_argument("--execute-short",action="store_true",help="Ask the operator before dispatching the registered short simulation plan")
    args=parser.parse_args()
    manifest,anchor,(t,targets)=load_release()
    preview={"release_sha256":RELEASE_SHA256,"short_sha256":manifest["files"]["short/plan.npz"],
             "full_simulation_passed":True,"short_simulation_passed":True,
             "short_seconds":float(t[-1]),"short_samples":len(t),"anchor_rad_m":anchor.tolist(),"motion_submitted":False}
    if not args.execute_short:
        if args.passive_check:
            from .feedback import PassiveFeedback
            with PassiveFeedback(max_age_ms=40) as receiver:
                observed=stationary_start(PassiveStart(receiver),anchor,time,lambda:None)
            check_measured_start(observed,targets,t)
            preview["passive_q_and_width"]=observed.tolist()
        if args.shadow_short:
            preview["rehearsal"]=passive_rehearsal(t,targets,anchor)
        print(json.dumps(preview,ensure_ascii=False,indent=2))
        return
    if not sys.stdin.isatty():
        raise RuntimeError("Open an attended terminal for the short demonstration")
    print(json.dumps(preview,ensure_ascii=False,indent=2),flush=True)
    yes=input("确认底座固定、无门无物、臂和线缆全程净空、现场人员能立即使用物理停止装置。仅运行短轨迹，Ctrl+C 可中止。确认请输入 SHORT：")
    if yes.strip() != "SHORT":
        print("未启动");return
    import fcntl
    cancelled=False
    def interrupt(*_):
        nonlocal cancelled
        cancelled=True
    for sig in (signal.SIGINT,signal.SIGTERM,signal.SIGHUP):
        signal.signal(sig,interrupt)
    def check():
        if cancelled:raise InterruptedError("Operator cancelled the short demonstration")
    run=RELEASE/"field_attempts"/datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    run.mkdir(parents=True,exist_ok=False)
    streams={name:io.StringIO() for name in ("tx.csv","commands.jsonl")}
    record=[]
    summary={"release_sha256":RELEASE_SHA256,"short_plan_sha256":preview["short_sha256"],"normal_arrival":False}
    field=None
    try:
        with ExitStack() as stack:
            lock=stack.enter_context(MOTION_LOCK.open("a"))
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            check()
            field=FieldDevice(stack,streams)
            execute_stream(field,t,targets,anchor,record,cancel=check)
            summary["normal_arrival"]=True
    except BaseException as exc:
        summary["error"]=repr(exc)
        print("已停止后续目标。请现场核实设备停止状态。",file=sys.stderr)
        raise
    finally:
        summary["hold"]=getattr(field,"hold_note",None)
        summary["completed_targets"]=len(record)
        for name,stream in streams.items():
            (run/name).write_text(stream.getvalue())
        (run/"feedback.jsonl").write_text("".join(json.dumps(item)+"\n" for item in record))
        (run/"result.json").write_text(json.dumps(summary,indent=2,ensure_ascii=False)+"\n")
        print(json.dumps(summary,ensure_ascii=False))


if __name__ == "__main__":
    main()
