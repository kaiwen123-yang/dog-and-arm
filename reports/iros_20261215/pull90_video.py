"""Offline D54 film comparison. No physics stepping, policies or training.

Each argument can be /path/to/run/id, /path/to/run/films/id.npz or
/path/to/run/receipts/id.json. Use --preview-only to check the cameras.
Playback is aligned to the first recorded OPEN sample for each film.
"""
import argparse
from bisect import bisect_right
from functools import lru_cache
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile

os.environ.update(MUJOCO_GL="osmesa", PYOPENGL_PLATFORM="osmesa",
                  CUDA_VISIBLE_DEVICES="", LIBGL_ALWAYS_SOFTWARE="1",
                  LP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                  OMP_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
import numpy as np
from PIL import Image, ImageDraw, ImageFont

MODEL_ROOT = Path("/root/autodl-tmp/mm09-20261210")
W, H = 1264, 734
VW, VH = 608, 340
BG, PANEL, WHITE = "#0B1520", "#122432", "#F0F6F8"
MUTED, TRACK, STOP, GOOD = "#A1B9CA", "#304758", "#FFAA83", "#6DE2BA"
COLORS = ("#F4BD72", "#6DD6F0")


def check(ok, text):
    if not ok:
        raise ValueError(text)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def paths(arg):
    p = Path(arg)
    if p.parent.name in ("films", "receipts"):
        root, key = p.parent.parent, p.stem
    else:
        root, key = p.parent, p.name
    return root / "films" / (key + ".npz"), root / "receipts" / (key + ".json")


class Film:
    def __init__(self, arg, label):
        file, receipt = paths(arg)
        self.r = r = read(receipt)
        self.key = file.stem
        check(r["id"] == self.key, "record id mismatch")
        with np.load(file, allow_pickle=False) as z:
            y = z["sample"]
        check(digest(y.tobytes()) == r["physical_sha"], "physical_sha " + self.key)
        check(y.ndim == 2 and y.shape[1] == 69 and np.isfinite(y).all(),
              "follow.py sample columns " + self.key)
        check(np.array_equal(y[:, 0], np.arange(0, r["steps"], 10)), "sample clock")
        self.y = y.astype(float)
        check(r.get("opening") is not None and np.any(y[:, 65] == 1), "no OPEN sample")
        self.zero = int(np.flatnonzero(y[:, 65] == 1)[0])
        self.zero_tick = 10 * self.zero
        check(0 <= self.zero_tick - r["opening"] < 10, "OPEN clock")
        self.duration = (r["steps"] - self.zero_tick) * .002
        self.final_sample = len(self.y) - self.zero - 1
        self.base = self.y[self.zero, 1:3]
        w, x, yq, z = self.y[self.zero, 4:8]
        axis = np.array([1 - 2 * (yq*yq + z*z), 2 * (x*yq + w*z)])
        self.axis = axis / np.linalg.norm(axis)
        self.label = label or str(r["group"]).replace("_", " ")
        self.side = r["task"][:4]
        self.goal = float(r["task"][4:])
        check(self.side in ("pull", "push") and self.goal > 0, "unexpected task")
        self.ends = [round(t * 500) for _, t in r["events"]]
        check(self.ends == sorted(self.ends), "event clock")
        self.phases = [s for s, _ in r["events"]] + [r.get("last") or "end"]
        self.cache = None

    def phase(self, i):
        if self.y[i, 65] == 1:
            return "OPEN"
        return self.phases[bisect_right(self.ends, 10*i)].replace("_", " ").upper()

    def pose(self, frame_tick, camera, m, data, view, opt, mj):
        # Cached only when the last recorded pose has already been displayed.
        i = min(self.zero + frame_tick, len(self.y)-1)
        check(i >= 0, "negative sample index")
        if self.cache is not None and self.cache["i"] == i:
            return self.cache
        p = self.y[i]
        data.qpos[:] = p[1:33]
        mj.mj_fwdPosition(m, data)
        tip = data.site("p4_grasp").xpos.copy()
        handle = data.site("door_single_" + ("front" if self.side == "pull" else "back") + "_handle").xpos.copy()
        gap = 1000 * np.linalg.norm(tip - handle)
        angle = math.degrees(p[32])
        long_mm = 1000 * float((p[1:3] - self.base) @ self.axis)

        def render(lookat, azimuth, elevation, distance):
            camera.lookat[:] = lookat
            camera.azimuth, camera.elevation, camera.distance = azimuth, elevation, distance
            view.update_scene(data, camera=camera, scene_option=opt)
            for flag in (mj.mjtRndFlag.mjRND_SHADOW, mj.mjtRndFlag.mjRND_REFLECTION):
                view.scene.flags[flag] = 0
            return Image.fromarray(view.render()).copy()

        pull = self.side == "pull"
        # The overview camera stays fixed in world coordinates, including retreat.
        wide = render([.77, .16, .49] if pull else [1.75, .07, .48],
                      -43 if pull else 124, -18, 2.95)
        # During release and withdrawal keep the close view on the actual gripper.
        # During grip the camera looks obliquely from the accessible face of the door.
        detail = render(tip, 54 + .72 * angle if pull else 135 + .65 * angle,
                        -28, .49)
        detail = detail.resize((250, 140), getattr(Image, "Resampling", Image).LANCZOS)
        self.cache = dict(i=i, wide=wide, detail=detail, gap=gap, angle=angle, tip=tip,
                          long_mm=long_mm, both=bool(p[68]), load=np.linalg.norm(p[62:65]),
                          support=int(np.count_nonzero(p[56:60] >= 1.)),
                          wheel_min=float(np.min(p[56:60])), phase=self.phase(i))
        return self.cache


@lru_cache(None)
def font(size, bold=False, mono=False):
    root = Path("/usr/share/fonts/truetype/dejavu")
    name = "DejaVuSans" + ("Mono" if mono else "") + ("-Bold" if bold else "") + ".ttf"
    for face in (name, "DejaVuSansMono.ttf"):
        try:
            return ImageFont.truetype(str(root / face), size)
        except OSError:
            pass
    raise OSError("DejaVu fonts required")


def text(draw, x, y, string, size=16, color=WHITE, bold=False, mono=False,
         right=False, width=None):
    string = str(string)
    face = font(size, bold, mono)
    while width and draw.textlength(string, font=face) > width and size > 12:
        size -= 1
        face = font(size, bold, mono)
    if width:
        while string and draw.textlength(string, font=face) > width:
            string = string[:-2] + "…" if len(string) > 2 else ""
    draw.text((x, y), string, fill=color, font=face, anchor="rm" if right else "lm")


def panel(board, draw, film, pose, j, tick, frozen):
    x = 16 + j * 624
    r = film.r
    c = COLORS[j]
    status = "PASS" if r["pass_strict"] else "STOP"
    color = (GOOD if r["pass_strict"] else STOP) if frozen else c
    draw.rounded_rectangle((x, 65, x+VW-1, 672), 10, fill=PANEL)
    text(draw, x+12, 88, ("A   " if j == 0 else "B   ") + film.label, 20, c, True, width=347)
    phase = pose["phase"]
    text(draw, x+VW-12, 88, (status + "  /  " if frozen else "") + phase,
         16, color, True, right=True, width=222)
    board.paste(pose["wide"], (x, 111))
    if frozen:
        draw.rectangle((x, 111, x+VW-1, 450), outline=color, width=3)
        draw.rounded_rectangle((x+10, 122, x+254, 153), 6, fill=BG)
        text(draw, x+19, 137, "%s   %+.3f s   /   FROZEN" % (status, film.duration),
             15, color, True, width=227)
    text(draw, x+11, 473, "DOOR", 14, MUTED, True)
    text(draw, x+76, 473, "%5.2f°" % pose["angle"], 23, c, True, True)
    draw.rounded_rectangle((x+182, 469, x+519, 477), 4, fill=TRACK)
    fill = int(337 * min(1., max(0., pose["angle"]/film.goal)))
    if fill > 0:
        draw.rectangle((x+182, 469, x+182+fill, 477), fill=c)
    text(draw, x+VW-12, 473, "%g°" % film.goal, 16, MUTED, True, right=True)
    board.paste(pose["detail"], (x+10, 495))
    draw.rectangle((x+10, 495, x+259, 634), outline=TRACK, width=1)
    gap = pose["gap"]
    metrics = [
        ("Base forward", "%+.1f mm" % pose["long_mm"], c),
        ("TCP to handle", "%.3f mm" % gap, WHITE),
        ("Grip / net door force", "%s  %.2f N" % ("BOTH" if pose["both"] else "NO PAIR",
                                                  pose["load"]), WHITE),
        ("Support / min wheel", "%d/4  %.1f N" % (pose["support"], pose["wheel_min"]), WHITE)]
    for k, (key, value, ink) in enumerate(metrics):
        y = 508 + 28*k
        text(draw, x+275, y, key, 15, MUTED, width=168)
        text(draw, x+VW-11, y, value, 17, ink, True, True, right=True, width=147)
    text(draw, x+275, 621, "TCP xyz  " + " ".join("%+.3f" % v for v in pose["tip"]) + " m",
         15, WHITE, mono=True, width=319)
    draw.line((x+12, 642, x+VW-12, 642), fill=TRACK)
    stamp = (pose["i"] - film.zero) * .02
    if frozen:
        reason = "All stages complete" if r["pass_strict"] else (r.get("failure") or "strict check failed")
        note = "%s   /   peak grip error %.5f mm" % (reason, r["tcp_mm"])
    else:
        note = "Measured pose %+.2f s   /   %s" % (stamp, film.key)
    text(draw, x+12, 657, note, 14, color if frozen else MUTED, mono=True, width=VW-24)


def frames(films, root, speed, fps, preview_only, at):
    import mujoco as mj
    a, b = films
    same = all(a.r.get(k) is not None and a.r.get(k) == b.r.get(k)
               for k in ("initial", "opening", "prefix"))
    check(a.r["task"] == b.r["task"], "incompatible task or door target")
    path = root / "B" / "native-models" / (a.side + ".mjb")
    check(digest(path.read_bytes()) == read(root / "lock.json")["models"][a.side], "model SHA")
    m = mj.MjModel.from_binary_path(str(path))
    check(m.nq == 32 and int(m.joint("door_single_hinge").qposadr[0]) == 31, "qpos layout")
    data, camera, opt = mj.MjData(m), mj.MjvCamera(), mj.MjvOption()
    m.vis.quality.offsamples = 1
    opt.sitegroup[:] = 0
    opt.geomgroup[3:] = 0
    # Integer sample indices only. At most 10 ms jitter per playback frame.
    start = -min(50, a.zero, b.zero)
    end = math.ceil(max(a.duration, b.duration)*50)
    n = math.ceil((end-start)*fps/(50*speed))
    ticks = [min(end, start+round(k*speed*50/fps)) for k in range(n+1)]
    ticks[-1] = end
    if at is None:
        stop = min(f.duration for f in films)
        at = min(stop+1.0, .64*end/50) if not a.r["pass_strict"] else .45*end/50
    target = max(start, min(end, round(at*50)))
    shot = min(range(len(ticks)), key=lambda k: abs(ticks[k]-target))
    sequence = [shot] if preview_only else range(len(ticks))
    scene = str(a.r["env"]) if a.r.get("env") == b.r.get("env") else "%s / %s" % (a.r["env"], b.r["env"])
    print("A:", a.key, "B:", b.key, "matched prefix:", same,
          "frames:", len(sequence), "end_s:", end/50, flush=True)
    with mj.Renderer(m, height=VH, width=VW) as view:
        for i in sequence:
            tick = ticks[i]
            board = Image.new("RGB", (W,H), BG)
            draw = ImageDraw.Draw(board)
            text(draw, 16, 29, "M1   /   PIPER H", 22, WHITE, True)
            text(draw, 232, 29, "%s %g°   ·   SCENE %s" % (a.side.upper(), a.goal, scene),
                 18, MUTED, True, width=300)
            text(draw, 556, 29, "MATCHED OPENING PREFIX" if same else "ALIGNED AT OPEN",
                 15, GOOD if same else MUTED, True, width=310)
            text(draw, W-16, 29, "%g×     T %+.2f s" % (speed, min(tick*.02, max(a.duration,b.duration))),
                 22, WHITE, True, True, right=True)
            draw.rectangle((16, 52, W-16, 55), fill=TRACK)
            draw.rectangle((16, 52, 16+int((W-32)*(tick-start)/(end-start)), 55), fill=COLORS[1])
            for j, film in enumerate(films):
                p = film.pose(tick, camera, m, data, view, opt, mj)
                panel(board, draw, film, p, j, tick, tick*.02 >= film.duration - 1.e-10)
            text(draw, 16, 692, "Recorded simulation   /   20 ms pose samples   /   t = 0 at first OPEN sample   /   forward along initial OPEN heading",
                 15, MUTED, width=W-32)
            text(draw, 16, 715, "Close view follows TCP   /   force and wheel loads are sampled   /   terminal peaks from 2 ms receipts   /   frozen side uses last recorded pose",
                 14, MUTED, width=W-32)
            yield board, i == shot, i == len(ticks)-1
            if (i+1) % 40 == 0:
                print("Rendered", i+1, "/", len(ticks), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--label-a")
    p.add_argument("--label-b")
    p.add_argument("--out", type=Path, default=Path("pull90"))
    p.add_argument("--model-root", type=Path, default=MODEL_ROOT)
    p.add_argument("--speed", type=float, default=5.)
    p.add_argument("--fps", type=int, default=15)
    p.add_argument("--max-mb", type=float, default=6.)
    p.add_argument("--preview-only", action="store_true")
    p.add_argument("--preview-at", type=float, help="open-relative seconds for the PNG")
    args = p.parse_args()
    check(4 <= args.speed <= 6 and 8 <= args.fps <= 30 and args.max_mb > 0, "speed 4–6, fps 8–30, positive size")
    out = args.out.with_suffix(".mp4")
    shot = args.out.with_suffix(".png")
    out.parent.mkdir(parents=True, exist_ok=True)
    films = [Film(args.a, args.label_a), Film(args.b, args.label_b)]
    images = frames(films, args.model_root, args.speed, args.fps, args.preview_only, args.preview_at)
    if args.preview_only:
        board, _, _ = next(images)
        board.save(shot)
        images.close()
        print(shot)
        return
    size = int(args.max_mb*1_000_000)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        tmp = Path(tmp)
        raw = tmp / "render.mp4"
        codec = ["-an", "-c:v", "libx264", "-threads", "1", "-preset", "veryfast",
                 "-pix_fmt", "yuv420p", "-movflags", "+faststart"]
        cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
               "-pixel_format", "rgb24", "-video_size", f"{W}x{H}", "-framerate", str(args.fps),
               "-i", "-", *codec, "-crf", "19", str(raw)]
        count = 0
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as enc:
            for board, preview, last in images:
                if preview:
                    board.save(shot)
                b = board.tobytes()
                for _ in range(1 + (args.fps if last else 0)):
                    enc.stdin.write(b)
                    count += 1
            enc.stdin.close()
            check(enc.wait() == 0, "ffmpeg failed")
        # Retry encoding from a temporary local stream only. Do not drop the final stages.
        chosen = raw
        for ratio in (.91, .74, .52):
            if chosen.stat().st_size <= size:
                break
            rate = max(64, int(size*8*args.fps*ratio/(count*1000)))
            chosen = tmp / "compact.mp4"
            subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-threads", "1",
                            "-i", str(raw), *codec, "-b:v", f"{rate}k", "-maxrate", f"{rate}k",
                            "-bufsize", f"{rate}k", str(chosen)], check=True)
        check(chosen.stat().st_size <= size, "MP4 size limit too small")
        chosen.replace(out)
        print(out, out.stat().st_size, "bytes", count, "frames", "PNG", shot, flush=True)


if __name__ == "__main__":
    main()
