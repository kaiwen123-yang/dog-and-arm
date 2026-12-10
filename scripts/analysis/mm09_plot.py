"""Run at repository root. Requires Matplotlib, NumPy and a CJK font."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt, font_manager as fm

src = Path("results/multimodal/mm08_20261210")
out = Path("results/planning/mm09_20261210")
out.mkdir(parents=True, exist_ok=True)
font = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
if Path(font).is_file():
    fm.fontManager.addfont(font)
    plt.rcParams["font.family"] = fm.FontProperties(fname=font).get_name()
else:
    plt.rcParams["font.family"] = ["Noto Sans CJK SC", "Microsoft YaHei", "SimHei"]
ink, blue, green, orange = "#182E47", "#1469B8", "#007969", "#BF4D20"
plt.rcParams.update({"font.size": 11, "text.color": ink, "axes.labelcolor": ink,
                     "xtick.color": ink, "ytick.color": ink, "axes.unicode_minus": False})
fig, (a, b) = plt.subplots(1, 2, figsize=(13.6, 5.45))
fig.subplots_adjust(left=.065, right=.975, top=.78, bottom=.21, wspace=.23)
fig.text(.04, .91, "MM08   |   手臂动了多少，离抓住还差多远", fontsize=20, weight="bold")
for ax in (a, b):
    ax.spines[:].set_visible(False)
    ax.grid(axis="y", color="#DEE6EF")
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=7)
a.set_title("成功交接后，推门手臂先远离把手", loc="left", pad=14, fontsize=14)
for i, label, col in [(0, "拉 15°", blue), (3, "推 25°", green)]:
    tr = np.load(src / f"examples/hybrid-{i}/trace.npy")
    start = np.flatnonzero(tr[:, 1] == 2)[0]
    dist = np.linalg.norm(tr[start:start+450, 3:6], axis=1)*1000
    a.plot(np.arange(len(dist))*.02, dist, label=label, lw=2.7, color=col)
a.set(xlim=(0, 9), ylim=(0, 750), xlabel="交接后时间（秒）", ylabel="工具中心到把手距离（mm）")
a.annotate("1 秒时 432 mm", xy=(1, 432), xytext=(2.3, 375), color=green,
           arrowprops=dict(arrowstyle="->", color=green))
a.axvline(5, ls=":", color="#798999")
a.text(5.12, 510, "预抓约 5 秒", color="#586578")
a.legend(frameon=False, loc="upper right")
b.set_title("B-local 末档靠得更近，仍没有到达", loc="left", pad=14, fontsize=14)
rows = [json.loads(s) for s in (src/"cases.jsonl").read_text().splitlines()]
cuts = [20, 100, 150, 200, 300]
for sign, rung, color in [(-1, 65536, "#87A9C7"), (1, 131072, orange)]:
    values = [r["nearest_tcp_m"]*1000 for r in rows if r["id"].startswith("G3-dev-B-local-") and r["rung"] == rung]
    assert len(values) == 384
    counts = [sum(v < cut for v in values) for cut in cuts]
    bars = b.bar(np.arange(5)+sign*.18, counts, width=.34, label=f"u{rung}", color=color)
    b.bar_label(bars, padding=4)
b.set(xticks=range(5), xticklabels=cuts, ylim=(0, 175), xlabel="最近距离低于此阈值（mm）", ylabel="累计案例数（每档 384 次）")
b.legend(frameon=False, loc="upper left")
fig.text(.04, .042, "左图为两条特权混合轨迹。右图为三个种子复用 128 个停稳入口，按每 20 ms 记录的距离统计。两图均不代表纯学生从头成功率。", color="#465C70")
fig.savefig(out/"diagnostics.png", dpi=135)
