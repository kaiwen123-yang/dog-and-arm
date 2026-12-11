"""Reproduce the two observations in video.md, without simulation or training."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
MOVIE09 = "a42147b6f257b33441eb585cb31f3de61264d3504c64b4a8475e9f43fa955220"
LOADS09 = "71e00423666773604a8ae2465d3ec692229c1cd18f468dfb286bffaa8371ba02"
MOVIE10 = "976babde10eca788577770a0e7ef85ca3aa35f473b46fa36de6780b85aac5a4c"
INK, MUTED = "#122c45", "#50647c"
COLORS = ["#ba3e18", "#007569", "#47639a"]


def checked(p, sha):
    if hashlib.sha256(p.read_bytes()).hexdigest() != sha:
        raise ValueError(f"SHA-256 mismatch in {p}")
    return p


def frames(p, width, height, count, indices):
    cmd = ["ffmpeg", "-nostdin", "-loglevel", "error", "-xerror", "-i", str(p),
           "-pix_fmt", "rgb24", "-f", "rawvideo", "-"]
    keep = {}
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as proc:
        for i in range(count):
            b = proc.stdout.read(width * height * 3)
            if len(b) != width * height * 3:
                raise ValueError(f"incomplete frame {i}")
            if i in indices:
                keep[i] = np.frombuffer(b, np.uint8).reshape(height, width, 3)
        if proc.stdout.read(1) or proc.wait():
            raise ValueError(f"unexpected frame count or decode error in {p}")
    return keep


def common(ax, title, xlim, ylim, xticks):
    ax.set_title(title, loc="left", pad=12, color=INK, size=13)
    ax.set(xlim=xlim, ylim=ylim, xticks=xticks)
    ax.spines[["top", "right", "left", "bottom"]].set_visible(False)
    ax.tick_params(length=0, pad=6, colors=MUTED, labelsize=10)
    ax.grid(axis="y", color="#d8e1ed", linewidth=.6)
    ax.set_axisbelow(True)


def verify_receipts(d, batches):
    rows, dev = {}, []
    for p in sorted(batches.glob("*/receipts.jsonl")):
        with p.open(encoding="utf-8") as stream:
            for line in stream:
                if "force-" not in line:
                    continue
                row = json.loads(line)
                key = row["spec"]["name"]
                if key.startswith("force-dev-"):
                    dev.append(row["result"])
                if row["spec"]["kind"] == "force":
                    if key in rows:
                        raise ValueError(f"duplicate job {key}")
                    rows[key] = row["result"]
    manifest = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    for m, identity in enumerate(manifest["source_ids"]):
        key = f"force-{m}-069"
        if rows[key]["id"] != identity:
            raise ValueError(key)
        for filename, sha in rows[key]["files"].items():
            checked(d/f"{key}-{filename}", sha)
    if len(rows) != 128 or len(dev) != 64:
        raise ValueError("expected 128 force windows and 64 force-dev trials at MM10 377938e5")
    for mode in range(8):
        r = [v for k,v in rows.items() if k.startswith(f"force-{mode}-")]
        print(mode, "passes", sum(v["outcome"] == "pass" for v in r), "/", len(r),
              "peak N median", np.median([v["force_peak"] for v in r]),
              "max angle median", np.median([v["max_angle"] for v in r]),
              "phase counts", np.bincount([v["peak_phase"] for v in r], minlength=10))
    keys = sorted(k for k in rows if k.startswith("force-0-"))
    for a in ["0.2", "1.0"]:
        measurements = [[rows[k.replace("force-0-", f"force-{m}-")]["at_angle"][a]
                         for m in (0,1)] for k in keys]
        x, y = np.asarray([pair for pair in measurements if None not in pair]).T
        print(a, "deg", len(x), "pairs", (x>y).sum(), "lower, medians",
              np.median(x), np.median(y), "paired change", np.median(y-x))
    print("force-dev full", sum(v["full_from_start"] for v in dev), "/", len(dev))


def mm10(d, out):
    f = frames(checked(d/"MM10-0069.mp4", MOVIE10), 1440, 680, 151, [150])
    fig = plt.figure(figsize=(12, 7.25))
    fig.text(.04, .945, "MM10   /   拉门 0069     •     同一抓持前状态下的三种机械臂指令", size=18, color=INK)
    fig.text(.04, .895, "取自 6.00 秒画面。左侧在 2.882 秒触发 6 N 限值后冻结，下方曲线按真实终点截断。", size=12, color=MUTED)
    force = fig.add_axes([.069, .125, .387, .286])
    angle = fig.add_axes([.556, .125, .387, .286])
    common(force, "门净力 (N)     |     末 12 个完整控制周期及触限点", [2.640, 2.886], [0, 6.35], np.arange(2.64, 2.89, .06))
    common(angle, "门角 (°)     |     抓持前快照之后的时间 (s)", [0, 6.15], [-.1, 5.65], range(7))
    force.axhline(6, lw=1, color=COLORS[0], ls="--")
    force.set_xlabel("抓持前快照之后的时间 (s)", labelpad=6, color=MUTED)
    angle.axhline(1, lw=.9, color=MUTED, ls="--")
    angle.text(.12, 1.26, "短窗标准 1°", size=10, color=MUTED)
    for m, name in enumerate(["原样 20 ms", "六关节线性插值", "固定目标"]):
        with np.load(d/f"force-{m}-069-force.npz") as a:
            s, w = a["substep"], a["wave"]
        with np.load(d/f"force-{m}-069-motion.npz") as b:
            np.testing.assert_array_equal(b["wave"], w)
        if m == 0:
            w0, s0 = w, s
        np.testing.assert_array_equal(w0[:850], w[:850])
        np.testing.assert_array_equal(s0[:850], s[:850])
        np.testing.assert_equal(np.flatnonzero(s[:, 2] == 4)[0], 850)
        np.testing.assert_equal(w[850:, 4].min(), 1)
        t = (1 + np.arange(len(w))) / 500
        periods = w[1320:1440, 0].reshape(12, 10)
        jumps = s[1320:1440:10, 19:25] - s[1319:1439:10, 19:25]
        print(name, "n", len(w), "peak N", w[:,0].max(), "last angle", w[-1,3],
              "peaks at substep 0", (periods.argmax(1)==0).sum(),
              "median command jump rad", np.median(np.linalg.norm(jumps, axis=1)))
        for a in (.2, 1.):
            hits = np.flatnonzero(w[:,3] >= a)
            if len(hits):
                j = hits[0]
                print(a, "deg reached at", t[j], "s. Opening peak N to that point", w[850:j+1,0].max())
        c = COLORS[m]
        x = .04 + .309*m
        fig.text(x, .839, f"{name}   /   {w[-1,3]:.3f}°   •   峰值 {w[:,0].max():.3f} N", size=11.5, color=c)
        ax = fig.add_axes([x, .479, .3, .344])
        ax.imshow(f[150][98:408, 20+472*m:476+472*m])
        ax.axis("off")
        force.plot(t, w[:,0], color=c, lw=1.45)
        angle.plot(t, w[:,3], color=c, lw=2.1)
        angle.scatter(t[-1], w[-1,3], s=23, color=c, zorder=4)
        if m == 0:
            force.scatter(t[-1], w[-1,0], s=26, color=c, zorder=4)
    fig.savefig(out/"mm10_0069.jpg", dpi=135, pil_kwargs={"quality":92})
    plt.close(fig)


def mm09(d, out):
    names = {0:"底盘接近", 305:"稳定后开始伸臂", 545:"伸臂末段，右指已有载荷", 555:"双指夹持，开始推门",
             790:"门已打开，保持", 858:"夹爪张开", 920:"机械臂撤离门把手", 1373:"底盘退回，终段尚余 16 ms"}
    f = frames(checked(d/(MOVIE09+".mp4"), MOVIE09), 800, 404, 1374, names)
    with np.load(checked(d/(LOADS09+".npz"), LOADS09)) as a:
        w = a["wave"]
    end = np.r_[np.flatnonzero(np.diff(w[:,0]))+1, len(w)]
    np.testing.assert_array_equal(end, [5040,6024,10909,11063,15394,16013,17162,18448,19948,22879,25408,27468])
    print("MM09 phase end seconds", end/500, "peak N", w[:,3].max(), "at", (w[:,3].argmax()+1)/500)
    print("L, R first positive seconds", ((w[:,4:6]>0).argmax(0)+1)/500)
    fig = plt.figure(figsize=(12, 11.5))
    fig.text(.035, .963, "MM09   /   推门 0018     •     从底盘接近到退回停车区", size=18, color=INK)
    fig.text(.035, .931, "工程模板成功样本，继承事件数为 0。每格左侧是全身视角，右侧是腕部相机。", size=12, color=MUTED)
    for k, (i, name) in enumerate(names.items()):
        x, y = .035 + .477*(k%2), .70 - .223*(k//2)
        fig.text(x, y+.191, f"{.04*i:05.2f} s     {name}", size=13, color=INK)
        ax = fig.add_axes([x, y, .453, .1775])
        ax.imshow(f[i][30:330])
        ax.axis("off")
    fig.savefig(out/"mm09_0018.jpg", dpi=125, pil_kwargs={"quality":91})
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mm10", type=Path, help="force-0069 directory")
    ap.add_argument("mm09", type=Path, help="directory containing the two SHA-256-named recovery files")
    ap.add_argument("--out", type=Path, default=ROOT)
    ap.add_argument("--batches", type=Path, help="optional MM10 batches directory at 377938e5")
    ap.add_argument("--font", default="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    font_manager.fontManager.addfont(args.font)
    plt.rcParams["font.family"] = font_manager.FontProperties(fname=args.font).get_name()
    if args.batches:
        verify_receipts(args.mm10, args.batches)
    mm10(args.mm10, args.out)
    mm09(args.mm09, args.out)
