"""Record DC1 in a separate H0 process while an optional read-only shadow runs."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import time

UNIT = "piper-wrist-camera.service"
SENSORS = "piper-wrist-sensors.service"
ROS_ENV = Path.home() / "projects/pi-piper/hardware/h0_ros_env.sh"
H0 = Path(__file__).resolve().parents[2] / "scripts/h0_record_camera.py"


def property_of(unit, field):
    return subprocess.check_output(["systemctl", "--user", "show", unit, "-p", field, "--value"], text=True).strip()


def ready(directory):
    try:
        status = json.loads((directory / "camera_live.json").read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return False
    streams = ("color", "depth", "color_info", "depth_info")
    return all(status["frames"].get(s, 0) > 0 for s in streams) and not status["worker_error"]


def record(directory, seconds, child):
    directory.mkdir(parents=True, exist_ok=False)
    began = time.monotonic_ns()
    unit_owned_pid = None
    recorder = None
    evidence = {"child_argv": child, "started_monotonic_ns": began}
    try:
        if property_of(UNIT, "ActiveState") == "inactive":
            subprocess.run(["systemctl", "--user", "start", UNIT], check=True)
            unit_owned_pid = property_of(UNIT, "MainPID")
        if property_of(UNIT, "ActiveState") != "active":
            raise RuntimeError("DC1 service is not active")
        with (directory / "capture.log").open("xb") as log:
            recorder = subprocess.Popen([
                "bash", str(ROS_ENV), "/usr/bin/python3", str(H0), str(directory),
                "--raw-directory", str(directory / "raw"), "--bag-seconds", "inf",
                "--sample-period", "5",
            ], stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            while not ready(directory):
                if recorder.poll() is not None:
                    raise RuntimeError("H0 recorder exited during startup; see capture.log")
                if time.monotonic_ns() - began > 30e9:
                    raise RuntimeError("RGB, depth and both CameraInfo streams did not become ready")
                time.sleep(.1)
            evidence["streams_ready_monotonic_ns"] = time.monotonic_ns()
            print("DC1 recording RGB, raw depth and two CameraInfo streams", flush=True)
            if child:
                evidence["child_exit"] = subprocess.run(child).returncode
            else:
                time.sleep(seconds)
            evidence["workload_ended_monotonic_ns"] = time.monotonic_ns()
            if recorder.poll() is not None:
                raise RuntimeError("Recorder stopped before workload completed")
    finally:
        try:
            if recorder is not None:
                if recorder.poll() is None:
                    recorder.send_signal(signal.SIGINT)
                evidence["recorder_exit"] = recorder.wait()
        finally:
            if (unit_owned_pid and unit_owned_pid != "0"
                    and property_of(UNIT, "MainPID") == unit_owned_pid
                    and property_of(SENSORS, "ActiveState") == "inactive"):
                subprocess.run(["systemctl", "--user", "stop", UNIT], check=True)
            evidence["ended_monotonic_ns"] = time.monotonic_ns()
            (directory / "session.json").write_text(json.dumps(evidence, indent=2) + "\n")
    if evidence.get("recorder_exit") != 0 or not ready(directory):
        raise RuntimeError("DC1 recording did not finish normally")
    return evidence.get("child_exit", 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=2., help="Sample length with no child")
    parser.add_argument("directory", type=Path, help="New NX result directory")
    parser.add_argument("command", nargs=argparse.REMAINDER, help="Optional shadow command after --")
    args = parser.parse_args()
    if args.seconds <= 0:
        parser.error("--seconds must be positive")
    child = args.command[1:] if args.command[:1] == ["--"] else args.command
    lock_path = Path(os.environ["XDG_RUNTIME_DIR"]) / "piper-desktop-camera.lock"
    with lock_path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return record(args.directory, args.seconds, child)


if __name__ == "__main__":
    raise SystemExit(main())
