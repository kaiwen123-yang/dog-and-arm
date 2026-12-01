"""Render the recorded 50 Hz fixed-arm pregrasp decisions at their original speed."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import mujoco as mj
import numpy as np


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def render(scene, run, output):
    source = run / "decision_qpos_target.npy"
    records = np.load(source, allow_pickle=False)
    summary = json.loads((run / "summary.json").read_bytes())
    spec = mj.MjSpec.from_file(str(scene))
    spec.add_texture(name="pregrasp_background", type=mj.mjtTexture.mjTEXTURE_SKYBOX,
                     builtin=mj.mjtBuiltin.mjBUILTIN_FLAT, width=16, height=96,
                     rgb1=[0.63, 0.68, 0.70], rgb2=[0.63, 0.68, 0.70])
    model = spec.compile()
    model.vis.headlight.ambient[:] = 0.45
    model.vis.headlight.diffuse[:] = 0.65
    count = summary["decisions"]
    if records.shape != (count, 1 + model.nq + 7) or not np.array_equal(records[:, 0], np.arange(count)):
        raise ValueError("Expected one complete qpos and seven targets per consecutive decision")
    if not np.isfinite(records).all() or abs(model.opt.timestep - 0.002) > 1e-9:
        raise ValueError("Invalid records or unexpected physical timestep")
    camera = mj.MjvCamera()
    camera.type = mj.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = [1.04, 0.39, 0.95]
    camera.azimuth, camera.elevation, camera.distance = 67, -14, 1.22
    scene_options = mj.MjvOption()
    scene_options.sitegroup[:] = 0
    data = mj.MjData(model)
    output.mkdir(parents=True, exist_ok=True)
    video = output / "simulated_pregrasp.mp4"
    command = ["ffmpeg", "-v", "error", "-n", "-f", "rawvideo", "-pix_fmt", "rgb24",
               "-s", "1280x720", "-r", "50", "-i", "-", "-an", "-c:v", "libx264",
               "-threads", "3", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
               "-vf", "drawtext=text='Piper H  |  Simulated pregrasp':fontcolor=white:fontsize=24:"
               "box=1:boxcolor=black@0.6:boxborderw=8:x=24:y=24", "-movflags", "+faststart", str(video)]
    with mj.Renderer(model, height=720, width=1280) as renderer:
        with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
            for row in records:
                data.qpos[:] = row[1:1 + model.nq]
                mj.mj_forward(model, data)
                renderer.update_scene(data, camera=camera, scene_option=scene_options)
                encoder.stdin.write(renderer.render().tobytes())
            encoder.stdin.close()
            if encoder.wait() != 0:
                raise RuntimeError("ffmpeg failed to encode the recorded pregrasp")
    probe = ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames", "-show_entries",
             "stream=codec_name,width,height,r_frame_rate,nb_read_frames,duration", "-of", "json", str(video)]
    stream = json.loads(subprocess.check_output(probe))["streams"][0]
    if int(stream["nb_read_frames"]) != count or stream["r_frame_rate"] != "50/1":
        raise RuntimeError("Decoded video does not match the 50 Hz decision series")
    report = dict(scope="Simulated no-contact pregrasp", render_engine=f"MuJoCo {mj.__version__}",
                  model=str(scene.resolve()), model_sha256=sha256(scene),
                  source=str(source.resolve()), source_sha256=sha256(source),
                  integration_engine=summary["mujoco"], integration_seconds=summary["integrated_seconds"],
                  sample_selection="All consecutive saved decision states; one frame per state.",
                  first_sample_s=0.0, last_sample_s=(count - 1) / 50, sample_period_s=0.02,
                  render_operation="qpos from saved state; mj_forward; scene render", new_physics_steps=0,
                  render_only_settings="Neutral background, headlight fill, no site overlays.",
                  camera=dict(lookat=camera.lookat.tolist(), azimuth=camera.azimuth,
                              elevation=camera.elevation, distance=camera.distance),
                  video=video.name, sha256=sha256(video), stream=stream)
    (output / "pregrasp_video.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    render(args.scene, args.run, args.output or args.run)
