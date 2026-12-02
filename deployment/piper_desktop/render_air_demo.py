"""Render a logged, unloaded Piper simulation and its causal TCP path (no integration)."""
import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
import subprocess
import tempfile

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .render_open import camera, digest, frames


PHASES = {
    "home": "初始姿态", "prepare": "准备", "pregrasp": "伸臂", "approach": "伸臂就位",
    "approach_arm": "伸臂就位", "grasp": "空夹", "open": "沿弧移动", "close": "沿弧移动",
    "open_arc": "正向圆弧", "close_arc": "返回圆弧", "hold": "保持", "release": "张开夹爪",
    "retreat_arm": "撤臂", "stow": "收臂", "final": "停稳", "settle": "停稳",
    "reach": "伸臂就位", "air_grasp": "空夹", "withdraw": "撤臂", "park": "返回起始姿态",
    "stopped": "停稳", "post_release_hold": "撤离后保持",
}


def path_and_bounds(model, qpos):
    data = mj.MjData(model)
    gripper = model.site("p4_grasp").id
    bodies = [i for i in range(model.nbody) if model.body(i).name.startswith("piper_")]
    points = []
    low, high = np.full(3, np.inf), np.full(3, -np.inf)
    for q in qpos:
        data.qpos[:] = q
        mj.mj_kinematics(model, data)
        p = data.site_xpos[gripper].copy()
        points.append(p)
        low = np.minimum(low, np.minimum(data.xpos[bodies].min(axis=0), p))
        high = np.maximum(high, np.maximum(data.xpos[bodies].max(axis=0), p))
    return np.asarray(points), low, high


def draw_trail(scene, points):
    """These geoms live in the rendered view and never enter the physics model."""
    size = np.zeros(3)
    rotation = np.eye(3).ravel()
    teal = np.array([0.04, 0.52, 0.55, .84], np.float32)
    for start, end in zip(points, points[1:]):
        if scene.ngeom >= scene.maxgeom:
            raise ValueError("Too many TCP trail segments for the render scene")
        geom = scene.geoms[scene.ngeom]
        mj.mjv_initGeom(geom, mj.mjtGeom.mjGEOM_CAPSULE, size, start, rotation, teal)
        mj.mjv_connector(geom, mj.mjtGeom.mjGEOM_CAPSULE, .0017, start, end)
        geom.category = mj.mjtCatBit.mjCAT_DECOR
        scene.ngeom += 1


def render(scene, run, output, preview):
    src = run / "trajectory.npz"
    summary_path = run / "simulation.json"
    summary = json.loads(summary_path.read_bytes())
    if summary["scene_sha256"] != digest(scene) or summary["trajectory_sha256"] != digest(src):
        raise ValueError("Scene or trajectory differs from the integrated run")
    with np.load(src, allow_pickle=False) as logs:
        qpos, times = logs["qpos"], logs["time_s"]
        phase_ids, phase_names = logs["phase_id"], logs["phase_names"].astype(str)
    indices, pts_ms = frames(times, fps=50)
    if not np.isclose(summary["duration_s"], times[-1], rtol=0, atol=1e-7):
        raise ValueError("Saved decision series does not span the simulation")
    if (qpos.shape != (len(times),8) or not np.isfinite(qpos).all() or phase_ids.shape != times.shape
            or phase_ids.dtype.kind not in "iu" or phase_ids.min()<0 or phase_ids.max()>=len(phase_names)):
        raise ValueError("Invalid eight-coordinate trajectory or phase index")
    # Add a neutral background to the render spec; the physical scene and log remain untouched.
    spec = mj.MjSpec.from_file(str(scene))
    if not any(t.type == mj.mjtTexture.mjTEXTURE_SKYBOX for t in spec.textures):
        spec.add_texture(name="air_replay_background",type=mj.mjtTexture.mjTEXTURE_SKYBOX,
                         builtin=mj.mjtBuiltin.mjBUILTIN_FLAT,width=16,height=96,
                         rgb1=[.62,.66,.67],rgb2=[.62,.66,.67])
    model = spec.compile()
    names = [model.joint(j).name for j in range(model.njnt)]
    expected = [f"piper_joint{i}" for i in range(1, 7)] + ["piper_gripper_joint1", "piper_gripper_joint2"]
    if set(names) != set(expected) or model.nv != 8 or model.nq != 8 or model.nu != 7:
        raise ValueError("Expected the unloaded eight-joint Piper scene")
    if any("door" in model.geom(i).name or "handle" in model.geom(i).name for i in range(model.ngeom)):
        raise ValueError("This renderer requires a scene without a door or handle")
    model.vis.headlight.ambient[:], model.vis.headlight.diffuse[:] = .48, .64
    model.vis.global_.offwidth = max(model.vis.global_.offwidth, 856)
    model.vis.global_.offheight = max(model.vis.global_.offheight, 590)
    fingers = [model.joint(name).qposadr.item() for name in expected[-2:]]
    tcp, low, high = path_and_bounds(model,qpos)
    span = high-low
    wide_cam = camera(63, -21, max(0.92,1.65*span[2]+.22,1.12*np.linalg.norm(span[:2])+.28))
    wide_cam.lookat[:] = (low+high)/2
    detail_cam = camera(65,-21,.35)
    opt = mj.MjvOption()
    opt.sitegroup[:] = 0
    font_dir = Path("/usr/share/fonts")
    regular = font_dir / "opentype/noto/NotoSansCJK-Regular.ttc"
    bold = font_dir / "opentype/noto/NotoSansCJK-Bold.ttc"
    mono = font_dir / "truetype/dejavu/DejaVuSansMono.ttf"
    title, label, phase_font, value, clock = [
        ImageFont.truetype(str(p),s) for p,s in ((bold,28),(regular,20),(bold,24),(mono,29),(mono,23))
    ]
    canvas = Image.new("RGB",(1280,720),"#f3f4f1")
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((0,0,1280,64),fill="#17242a")
    variant = summary["mode"]
    phase_labels = []
    for name in phase_names:
        direction, separator, phase = name.partition("/")
        if separator:
            phase_labels.append({"open":"正向", "close":"返回"}[direction] + " · " + PHASES[phase])
        else:
            phase_labels.append(PHASES.get(name, name))
    suffix = {"short": " · 短程", "full": " · 完整回合"}.get(variant, "")
    draw.text((22,12),"Piper H   固定臂空载运动仿真" + suffix,font=title,fill="white")
    draw.line((22,686,60,686),fill="#188c8d",width=4)
    draw.text((69,667),"末端已走过的轨迹",font=label,fill="#334952")
    draw.text((888,465),"夹爪近景",font=label,fill="#334952")
    draw.line((888,506,1257,506),fill="#c4cdca")
    draw.text((888,520),"运动阶段",font=label,fill="#53655d")
    draw.text((888,603),"夹口全宽",font=label,fill="#53655d")
    draw.text((1079,603),"末端相对底座高度",font=label,fill="#53655d")
    output.mkdir(parents=True,exist_ok=True)
    video = output / f"simulated_air_{variant}.mp4"
    manifest = output / "air_video.json"
    if not preview and (video.exists() or manifest.exists()):
        raise FileExistsError("Choose a fresh output directory")
    data = mj.MjData(model)
    trail_indices = [0]
    for i in range(1,len(tcp)):
        if np.linalg.norm(tcp[i]-tcp[trail_indices[-1]]) >= .012:
            trail_indices.append(i)
    trail_indices = np.asarray(trail_indices)
    if preview:
        samples = [0,len(qpos)-1]
        for phase in np.unique(phase_ids):
            rows=np.flatnonzero(phase_ids==phase)
            samples.append(rows[len(rows)//2])
        indices=np.unique(samples)
        pts_ms=np.rint(times[indices]*1000).astype(np.int64)
    timing = f"settb=1/1000,setpts='if(eq(N,{len(indices)-1}),{int(pts_ms[-1])},N*20)'"
    with tempfile.TemporaryDirectory(dir=output) as directory:
        candidate=Path(directory)/"air.mp4"
        command=["ffmpeg","-v","error","-f","rawvideo","-pix_fmt","rgb24","-s","1280x720","-r","50","-i","-",
                 "-vf",timing,"-vsync","vfr","-enc_time_base","1:1000","-video_track_timescale","1000","-c:v","libx264",
                 "-threads","3","-preset","fast","-crf","18","-pix_fmt","yuv420p","-movflags","+faststart",str(candidate)]
        with mj.Renderer(model,height=590,width=856) as wide, mj.Renderer(model,height=375,width=370) as close:
            with (nullcontext() if preview else subprocess.Popen(command,stdin=subprocess.PIPE)) as encoder:
                for idx,ms in zip(indices,pts_ms):
                    data.qpos[:]=qpos[idx]
                    mj.mj_forward(model,data)
                    wide.update_scene(data,camera=wide_cam,scene_option=opt)
                    points=tcp[trail_indices[:np.searchsorted(trail_indices,idx,side="right")]]
                    draw_trail(wide.scene,points)
                    palm = data.body("piper_gripper_base")
                    detail_cam.lookat[:] = .83*tcp[idx] + .17*palm.xpos
                    # View across the two fingers from above their tips as the wrist turns.
                    eye = palm.xmat.reshape(3,3) @ np.array([-.72, -.22, 1.])
                    detail_cam.azimuth = np.rad2deg(np.arctan2(-eye[1], -eye[0]))
                    detail_cam.elevation = np.rad2deg(np.arctan2(-eye[2], np.hypot(eye[0], eye[1])))
                    close.update_scene(data,camera=detail_cam,scene_option=opt)
                    frame=canvas.copy()
                    frame.paste(Image.fromarray(wide.render()),(12,74))
                    frame.paste(Image.fromarray(close.render()),(888,78))
                    hud=ImageDraw.Draw(frame)
                    hud.text((1256,31),f"{ms/1000:6.2f} s  |  1.0x",font=clock,anchor="rm",fill="white")
                    hud.text((888,551),phase_labels[phase_ids[idx]],font=phase_font,fill="#21373a")
                    width=1000*(qpos[idx,fingers[0]]-qpos[idx,fingers[1]])
                    height=1000*(tcp[idx,2]-data.body("piper_base_link").xpos[2])
                    hud.text((888,642),f"{width:4.1f} mm",font=value,fill="#21373a")
                    hud.text((1079,642),f"{height:.0f} mm",font=value,fill="#21373a")
                    if preview:
                        frame.save(output/f"frame-{idx:06d}.jpg",quality=90)
                    else:
                        encoder.stdin.write(frame.tobytes())
                if preview:
                    return
                encoder.stdin.close()
                if encoder.wait():
                    raise RuntimeError("Encoding failed")
        params=["ffprobe","-v","error","-select_streams","v:0","-show_frames","-show_entries",
                "frame=best_effort_timestamp_time:stream=width,height,codec_name,duration","-of","json",str(candidate)]
        probe=json.loads(subprocess.check_output(params))
        decoded=[float(x["best_effort_timestamp_time"]) for x in probe["frames"]]
        if len(decoded)!=len(indices) or not np.allclose(decoded,pts_ms/1000,rtol=0,atol=1e-6):
            raise ValueError("Decoded presentation times differ from recorded simulation times")
        report=dict(variant=variant, physical_scene=str(scene.resolve()),scene_sha256=digest(scene),trajectory=str(src.resolve()),
                    trajectory_sha256=digest(src),simulation_sha256=digest(summary_path),render_mujoco=mj.__version__,
                    scope="Unloaded fixed Piper, no door or handle",extra_physics_steps=0,
                    views=["Fixed whole-arm view", "Gripper-relative view across the physical fingers"],
                    trace="p4_grasp FK of recorded qpos, causal polyline with 12 mm spatial sampling; render-only.",
                    phase_names=phase_names.tolist(),source_states=len(qpos),frames=len(decoded),fps=50,
                    first_pts_s=decoded[0],last_pts_s=decoded[-1],all_source_timestamps_verified=True,
                    decoded_stream=probe["streams"][0],bytes=candidate.stat().st_size,sha256=digest(candidate),video=video.name)
        tmp_manifest=Path(directory)/"manifest.json"
        tmp_manifest.write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
        os.link(candidate,video)
        os.link(tmp_manifest,manifest)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene",type=Path)
    parser.add_argument("run",type=Path)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--preview",action="store_true")
    args=parser.parse_args()
    render(args.scene,args.run,args.output or args.run,args.preview)
