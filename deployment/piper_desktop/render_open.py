"""Render a recorded fixed-arm simulation, retaining its measured final sample and clock."""

import argparse
from collections import Counter
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont


PHASE_ZH = {
    "pregrasp": "预抓取", "approach_arm": "接近把手", "approach": "接近把手",
    "grasp": "抓持把手", "regrasp": "重新抓持", "open": "开门", "close": "关门", "hold": "保持", "release": "释放",
    "retreat_arm": "撤臂", "retract": "撤臂", "post_release_hold": "释放后保持",
    "stow": "收臂", "final": "停稳", "settle": "停稳", "final_hold": "停稳",
}


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def camera(azimuth, elevation, distance):
    cam = mj.MjvCamera()
    cam.type = mj.mjtCamera.mjCAMERA_FREE
    cam.azimuth, cam.elevation, cam.distance = azimuth, elevation, distance
    return cam


def frames(times, fps=25):
    # The last recorded substep can be shorter than a decision on a failed run.
    if times.ndim != 1 or len(times) < 2 or abs(times[0]) > 1e-8 or np.any(np.diff(times) <= 0):
        raise ValueError("Expected increasing physical timestamps beginning at zero")
    elapsed_ms = np.rint(times * 1000).astype(np.int64)
    if not np.allclose(times, elapsed_ms / 1000, atol=1e-7, rtol=0):
        raise ValueError("Simulation clock cannot be represented in milliseconds")
    diffs = np.diff(elapsed_ms)
    if not np.all(diffs[:-1] == 20) or not 0 < diffs[-1] <= 20:
        raise ValueError("Expected 20 ms decisions and an optional partial last interval")
    # A combined rollout keeps every 20 ms decision, including the handoff.
    indices = np.unique(np.r_[np.arange(0, len(times), 50 // fps), len(times) - 1])
    return indices, elapsed_ms[indices]


def render(scene, run, output, preview=False):
    trajectory = run / "trajectory.npz"
    simulation = json.loads((run / "simulation.json").read_bytes())
    judge_path = run / "judge.json"
    judge = json.loads(judge_path.read_bytes())
    operation = judge.get("operation", "open")
    direction = simulation["direction"]
    if direction == "pull":
        direction = "open"
    if operation not in ("open", "close", "open_close") or operation != direction:
        raise ValueError("Judge and simulation describe different operations")
    combined = operation == "open_close"
    if simulation["scene_sha256"] != digest(scene) or judge["trace_sha256"] != digest(run / "physics.npz"):
        raise ValueError("Scene or judge does not match this physical rollout")
    with np.load(trajectory, allow_pickle=False) as saved:
        qpos, times = saved["qpos"], saved["time_s"]
        phase_ids, names = saved["phase_id"], saved["phase_names"].astype(str)
    fps = 50 if combined else 25
    indices, timestamps_ms = frames(times, fps)
    if len(times) != simulation["decision_count"] + 1 or abs(times[-1] - simulation["integrated_s"]) > 1e-7:
        raise ValueError("Saved state series does not span the recorded simulation")
    if phase_ids.shape != times.shape or phase_ids.dtype.kind not in "iu":
        raise ValueError("Expected one integer phase index per physical state")
    if np.any(phase_ids < 0) or np.any(phase_ids >= len(names)):
        raise ValueError("Phase index outside the trajectory's name table")
    labels = []
    segments = []
    for name in names:
        if combined:
            segment, separator, phase = name.partition("/")
            if not separator or segment not in ("open", "close") or not phase:
                raise ValueError(f"Combined phase requires open/ or close/ prefix: {name}")
        else:
            segment, phase = operation, name
        label = "重新抓持" if segment == "close" and phase == "grasp" else PHASE_ZH.get(phase, phase)
        if combined and phase == segment:
            label = "转动门扇"
        segments.append(segment)
        labels.append(("开门" if segment == "open" else "关门") + " · " + label if combined else label)
    handoff = None
    if combined:
        closing_rows = np.array(segments)[phase_ids] == "close"
        if closing_rows[0] or np.any(closing_rows[:-1] & ~closing_rows[1:]) or (judge["success"] and not closing_rows[-1]):
            raise ValueError("Expected a single transition from opening to closing")
        if closing_rows.any():
            k = int(np.flatnonzero(closing_rows)[0])
            handoff = {"first_close_phase_row": k, "first_close_phase_pts_s": float(times[k]),
                       "last_open_phase_pts_s": float(times[k-1])}
    spec = mj.MjSpec.from_file(str(scene))
    spec.add_texture(name="open_replay_background", type=mj.mjtTexture.mjTEXTURE_SKYBOX,
                     builtin=mj.mjtBuiltin.mjBUILTIN_FLAT, width=16, height=96,
                     rgb1=[0.63, 0.68, 0.70], rgb2=[0.63, 0.68, 0.70])
    model = spec.compile()
    if qpos.shape != (len(times), model.nq) or not np.isfinite(qpos).all():
        raise ValueError("Invalid number of states or qpos dimensions for the supplied scene")
    model.vis.headlight.ambient[:] = 0.45
    model.vis.headlight.diffuse[:] = 0.65
    data = mj.MjData(model)
    data.qpos[:] = qpos[0]
    mj.mj_forward(model, data)
    hinge = model.joint("door_single_hinge").qposadr.item()
    fingers = [model.joint(f"piper_gripper_joint{i}").qposadr.item() for i in (1, 2)]
    base = data.body("piper_base_link").xpos.copy()
    panel = data.geom("door_single_panel").xpos.copy()
    main = camera(46, -9, 2.78)
    main.lookat[:] = 0.45 * base + 0.55 * panel
    main.lookat[2] = panel[2]
    detail = camera(72, -28, 0.43)
    options = mj.MjvOption()
    options.sitegroup[:] = 0
    fonts = Path("/usr/share/fonts")
    ui = fonts / "opentype/noto/NotoSansCJK-Regular.ttc"
    bold = fonts / "opentype/noto/NotoSansCJK-Bold.ttc"
    mono = fonts / "truetype/dejavu/DejaVuSansMono.ttf"
    title, label, value, phase_font, clock = [
        ImageFont.truetype(str(p), size) for p, size in ((bold, 28), (ui, 20), (mono, 30), (bold, 25), (mono, 23))
    ]
    canvas = Image.new("RGB", (1280, 720), "#f3f4f1")
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((0, 0, 1280, 64), fill="#17242a")
    heading = {"open":"固定臂开门仿真", "close":"固定臂关门仿真", "open_close":"固定臂连续开门与关门仿真"}
    draw.text((22, 12), "Piper H   " + heading[operation], font=title, fill="white")
    draw.text((22, 669), "全景", font=label, fill="#334952")
    verdict = "回合判定通过" if judge["success"] else "回合判定未通过"
    if judge.get("failure"):
        verdict += f"     首次失败  {judge['failure']['time_s']:.2f} s"
    draw.text((834, 683), verdict, anchor="rm", font=label, fill="#334952")
    draw.text((872, 465), "夹爪近景", font=label, fill="#334952")
    draw.line((872, 507, 1258, 507), fill="#c4cdca", width=1)
    draw.text((872, 523), "参考阶段", font=label, fill="#53655d")
    draw.text((872, 609), "仿真门角", font=label, fill="#53655d")
    draw.text((1086, 609), "夹口全宽", font=label, fill="#53655d")
    output.mkdir(parents=True, exist_ok=True)
    video = output / f"simulated_{operation}.mp4"
    manifest = output / f"{operation}_video.json"
    if not preview and (video.exists() or manifest.exists()):
        raise FileExistsError("Choose a fresh output directory, or use its existing recording")
    # The final recorded state gets its own true PTS even after a partial control interval.
    timing = f"settb=1/1000,setpts='if(eq(N,{len(indices)-1}),{int(timestamps_ms[-1])},N*{1000 // fps})'"
    with tempfile.TemporaryDirectory(dir=output) as directory:
        candidate = Path(directory) / "simulation.mp4"
        command = ["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "1280x720",
                   "-r", str(fps), "-i", "-", "-vf", timing, "-vsync", "vfr", "-enc_time_base", "1:1000",
                   "-video_track_timescale", "1000", "-c:v", "libx264", "-threads", "3", "-preset", "fast",
                   "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(candidate)]
        with mj.Renderer(model, height=590, width=834) as wide, mj.Renderer(model, height=375, width=388) as close:
            if preview:
                selected = [0, len(times) - 1]
                for phase_id in np.unique(phase_ids):
                    positions = np.flatnonzero(phase_ids == phase_id)
                    selected.append(positions[len(positions) // 2])
                indices = np.unique(selected)
                timestamps_ms = np.rint(times[indices] * 1000).astype(np.int64)
            with (nullcontext() if preview else subprocess.Popen(command, stdin=subprocess.PIPE)) as encoder:
                for k, ms in zip(indices, timestamps_ms):
                    data.qpos[:] = qpos[k]
                    mj.mj_forward(model, data)
                    tcp = data.site("p4_grasp").xpos
                    toward_handle = data.site("door_single_front_handle").xpos - tcp
                    detail.lookat[:] = tcp + toward_handle * min(0.5, 0.065 / max(1e-6, np.linalg.norm(toward_handle)))
                    angle = float(np.rad2deg(data.qpos[hinge]))
                    # Stay on the gripping face of the moving door.
                    detail.azimuth = 62 + 0.65 * angle
                    wide.update_scene(data, camera=main, scene_option=options)
                    close.update_scene(data, camera=detail, scene_option=options)
                    frame = canvas.copy()
                    frame.paste(Image.fromarray(wide.render()), (14, 74))
                    frame.paste(Image.fromarray(close.render()), (872, 78))
                    hud = ImageDraw.Draw(frame)
                    hud.text((1256, 31), f"{ms / 1000:6.2f} s  |  1.0x", font=clock, anchor="rm", fill="white")
                    hud.text((872, 551), labels[phase_ids[k]], font=phase_font, fill="#1d3236")
                    display_angle = round(angle, 2) + 0.0
                    hud.text((872, 644), f"{display_angle:5.2f}°", font=value, fill="#1d3236")
                    jaw_mm = 1000 * (data.qpos[fingers[0]] - data.qpos[fingers[1]])
                    hud.text((1086, 644), f"{jaw_mm:4.1f} mm", font=value, fill="#1d3236")
                    if preview:
                        frame.save(output / f"frame-{k:05d}.jpg", quality=90)
                    else:
                        encoder.stdin.write(frame.tobytes())
                if preview:
                    return
                encoder.stdin.close()
                if encoder.wait():
                    raise RuntimeError("Encoding failed")
        probe = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_frames", "-show_entries",
                 "frame=best_effort_timestamp_time:stream=width,height,codec_name,duration", "-of", "json", str(candidate)]
        decoded = json.loads(subprocess.check_output(probe))
        pts = [float(f["best_effort_timestamp_time"]) for f in decoded["frames"]]
        if len(pts) != len(indices) or not np.allclose(pts, timestamps_ms / 1000, atol=1e-6, rtol=0):
            raise ValueError("Decoded presentation timestamps differ from the original simulation")
        report = dict(operation=operation, trajectory=str(trajectory.resolve()), trajectory_sha256=digest(trajectory),
                      simulation_sha256=digest(run / "simulation.json"),
                      fixture=str(scene.resolve()), fixture_sha256=digest(scene), render_mujoco=mj.__version__,
                      simulation_mujoco=simulation["mujoco"], controller=simulation["controller"],
                      servo_calibration_sha256=simulation.get("servo_calibration_sha256"),
                      render_method="Assign recorded qpos, run mj_forward, render two views; no physics steps.",
                      original_states=len(times), rendered_frames=len(indices), first_sample_s=float(times[0]),
                      last_sample_s=float(times[-1]), nominal_fps=fps, last_frame_pts_s=pts[-1],
                      source_phase_names=names.tolist(), rendered_phase_counts=dict(Counter(names[phase_ids[indices]])),
                      hinge_joint="door_single_hinge",
                      jaw_width_formula_m="qpos[piper_gripper_joint1] - qpos[piper_gripper_joint2]",
                      jaw_qpos_indices=fingers,
                      final_door_deg=float(np.rad2deg(qpos[-1, hinge])),
                      viewports=["Whole fixed arm and door", "Jaw and nearby handle"],
                      original_verdict=judge["success"], first_failure=judge.get("failure"),
                      judge_sha256=digest(judge_path), original_physics_sha256=judge["trace_sha256"],
                      video=video.name, sha256=digest(candidate), decoded_stream=decoded["streams"][0],
                      decoded_timestamps_checked=True, new_physics_steps=0)
        if combined:
            report["phase_transition"] = handoff
            report["peak_recorded_door_deg"] = float(np.rad2deg(qpos[:, hinge]).max())
            if handoff:
                handoff["first_close_phase_door_deg"] = float(np.rad2deg(qpos[handoff["first_close_phase_row"], hinge]))
        (Path(directory) / manifest.name).write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        os.link(candidate, video)
        os.link(Path(directory) / manifest.name, manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--preview", action="store_true", help="render the endpoints and midpoint of each reference phase")
    args = parser.parse_args()
    render(args.scene, args.run, args.output or args.run, args.preview)
