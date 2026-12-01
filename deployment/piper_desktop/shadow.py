"""Passive real-feedback u1 shadow. An NPZ stores each predicted command with its feedback."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from .feedback import PassiveFeedback
from .history import DeskHistory
from .policy import Policy, build_goal, file_sha256


def counters(channel):
    base = Path("/sys/class/net") / channel / "statistics"
    return {k: int((base/k).read_text()) for k in ("tx_packets", "rx_packets", "rx_errors", "rx_dropped")}


def stats(samples):
    if not len(samples):
        return None
    return dict(zip(("p50","p95","p99","max"), np.percentile(samples, (50,95,99,100)).tolist()))


def run(args):
    period = 20_000_000
    clock = time.monotonic_ns
    torch.set_num_threads(1)
    policy = Policy(args.bundle, args.device)
    with np.load(args.reference, allow_pickle=False) as f:
        ref = {k: f[k] for k in f.files}
    if args.ticks < 2 or not 0 < args.phase_rate <= 1 or (args.ticks-1)*args.phase_rate >= len(ref["qpos"]):
        raise ValueError("Requested shadow must stay within the pregrasp reference")
    initial = ref["qpos"][0]
    history = DeskHistory(policy.manifest, initial[3:7])
    tx = None
    rows = []
    timings = []
    skipped = 0
    error = None
    args.output.mkdir(parents=True, exist_ok=False)
    summary = dict(task="PiperH-Desk-Hybrid-v1", mode="shadow", commands_sent=0,
                   previous_action="zero reset context throughout; this process sent no targets",
                   geometry="nominal parked level virtual root; field mounting unregistered",
                   reference_sha256=file_sha256(args.reference), bundle_manifest_sha256=file_sha256(args.bundle/"manifest.json"),
                   camera_condition=args.camera_condition, phase_rate=args.phase_rate, device=args.device,
                   requested_slots=args.ticks, policy_period_ms=20, started_unix_ns=time.time_ns())
    try:
        receiver = PassiveFeedback(max_age_ms=20)
        with receiver:
            tx = counters(receiver.interface)
            # Warm-up uses the first real feedback only. Discard its history before the recorded reset.
            for _ in range(6):
                r = receiver.sample()
                h = history.update(r.joints_rad, r.width_m, r.joint_velocity_rad_s, r.width_velocity_m_s)
                policy.predict(h, build_goal(ref, 0, initial[:3], initial[3:7], args.phase_rate))
            history.rows = None
            start = clock()
            slot = 0
            while slot < args.ticks:
                due = start + slot*period
                if due > clock():
                    time.sleep(max(0., (due-clock())/1e9))
                wake = clock()
                missed = (wake-due)//period
                if missed:
                    slot += missed
                    skipped += min(missed, args.ticks - (slot-missed))
                    history.rows = None
                    due += missed*period
                if slot >= args.ticks:
                    break
                r = receiver.sample()
                feedback = clock()
                age = r.age_ms
                frame = slot*args.phase_rate
                h = history.update(r.joints_rad, r.width_m, r.joint_velocity_rad_s, r.width_velocity_m_s)
                g = build_goal(ref, frame, initial[:3], initial[3:7], args.phase_rate,
                               reference_tail=policy.manifest["reference_tail"])
                assembled = clock()
                raw, clipped, target = policy.predict(h, g)
                inferred = clock()
                rows.append((slot, wake, frame, r.joint_time_ns, r.width_time_ns,
                             [*r.joints_rad, r.width_m], [*r.joint_velocity_rad_s, r.width_velocity_m_s],
                             raw, clipped, target, r.rx_overflow))
                logged = clock()
                timings.append([(wake-due)/1e6, age, (feedback-wake)/1e6, (assembled-feedback)/1e6,
                                (inferred-assembled)/1e6, (logged-inferred)/1e6, (logged-wake)/1e6,
                                (logged-due)/1e6])
                slot += 1
            summary.update(joint_groups=receiver.group_count, width_frames=receiver.width_count,
                           rejected_groups=receiver.rejected_groups)
    except (Exception, KeyboardInterrupt) as exc:
        error = repr(exc)
    finally:
        if tx is not None:
            after = counters(receiver.interface)
            summary["can_delta"] = {k:after[k]-v for k,v in tx.items()}
        times = np.asarray(timings).reshape(-1,8)
        keys = ("wake_late","feedback_age","read_feedback","history_and_goal","actor_and_map",
                "append_record","work","deadline_elapsed")
        metrics = {k:stats(times[:,i]) for i,k in enumerate(keys)}
        metrics["start_interval"] = stats(np.diff([r[1] for r in rows])/1e6)
        summary.update(error=error, decision_count=len(rows), skipped_slots=int(skipped),
                       completed_after_deadline=int(np.count_nonzero(times[:,-1]>20)), timing_ms=metrics,
                       end_unix_ns=time.time_ns(), socket_overflow=rows[-1][-1] if rows else None)
        fields = ("slot","monotonic_ns","reference_frame","joint_ns","width_ns","feedback7","velocity7",
                  "raw23","clipped23","predicted_target7","socket_overflow")
        np.savez(args.output/"decisions.npz", **{k:np.asarray([r[i] for r in rows]) for i,k in enumerate(fields)},
                 timing_ms=times, timing_fields=np.array(keys))
        (args.output/"summary.json").write_text(json.dumps(summary, indent=2)+"\n")
        print(json.dumps(summary))
    return error is None


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("bundle", "reference", "output"):
        p.add_argument(k, type=Path)
    p.add_argument("--device", choices=["cuda","cpu"], default="cpu")
    p.add_argument("--ticks", type=int, default=250)
    p.add_argument("--phase-rate", type=float, default=.25)
    p.add_argument("--camera-condition", default="unobserved")
    raise SystemExit(0 if run(p.parse_args()) else 2)
