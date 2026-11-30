"""Plot the saved camera positions and the two clocks on the same measured route."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter


out = Path(__file__).resolve().parent
d = json.loads((out / "four_methods.json").read_text(encoding="utf-8"))
plt.rcParams.update({
    "font.family": "Microsoft YaHei", "axes.unicode_minus": False,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
    "axes.edgecolor": "#89939b", "xtick.color": "#46515b", "ytick.color": "#46515b",
    "axes.labelcolor": "#33414d", "savefig.facecolor": "white",
})
ref = np.array(d["reference"])
time = np.linspace(0, 1, len(ref))
targets = d["targets"]
methods = [("arc_rule", "单拐角规则", "#176d87"), ("joint", "Path–Tempo 联合学习", "#bc532d")]
neutral = "#414e59"
target_color = "#66518c"
fig = plt.figure(figsize=(10.8, 8.1))
gs = fig.add_gridspec(2, 2, left=.083, right=.973, top=.815, bottom=.11,
                      hspace=.53, wspace=.25)
fig.text(.08, .967, "同一条路线，两次转弯", fontsize=21, weight="bold", color="#172b3a")
fig.text(.08, .918, f"DataDoP   {d['clip']}     /     目标为镜头时长的 20% 和 80%     /     固定权重 · 种子 {d['seed']}",
         color="#46515b", fontsize=10.7)
fig.text(.08, .851, "从文字生成的实际轨迹", fontsize=12, weight="bold", color="#172b3a")
fig.text(.08, .419, "给定同一条双拐角路线，只比较到达时间", fontsize=12, weight="bold", color="#172b3a")

all_paths = [ref] + [np.array(d["conditions"]["text_only"][key]["poses"]) for key, _, _ in methods]
xmin = min(p[:, 0].min() for p in all_paths) - .037
xmax = max(p[:, 0].max() for p in all_paths) + .057
ymin = min((-p[:, 2]).min() for p in all_paths) - .032
ymax = max((-p[:, 2]).max() for p in all_paths) + .042
for i, (key, title, color) in enumerate(methods):
    ax = fig.add_subplot(gs[0, i])
    p = np.array(d["conditions"]["text_only"][key]["poses"])
    ax.plot(ref[:, 0], -ref[:, 2], color=neutral, lw=1.7, ls="--", zorder=2)
    ax.plot(p[:, 0], -p[:, 2], color=color, lw=2.9, zorder=3)
    ax.scatter([0], [0], marker="+", color=neutral, linewidths=1.8, s=43, zorder=6)
    for n, b in enumerate(d["truth"], 1):
        x, _, z = b["xyz"]
        ax.scatter(x, -z, marker="D", facecolor="white", edgecolor=neutral, s=51, lw=1.35, zorder=4)
        ax.annotate(str(n), (x, -z), xytext=(4, 6), textcoords="offset points",
                    color=neutral, weight="bold", fontsize=9)
    for t, marker in zip(targets, ["o", "^"]):
        pos = p[int(round(t * (len(p)-1)))]
        ax.scatter(pos[0], -pos[2], marker=marker, color=color, edgecolor="white", lw=1, s=66, zorder=6)
    ax.set(aspect="equal", xlim=(xmin, xmax), ylim=(ymin, ymax), xlabel="向右 X", ylabel="向前 −Z")
    ax.grid(alpha=.17)
    ax.set_title(title, color=color, fontsize=13, pad=5)
    ax = fig.add_subplot(gs[1, i])
    m = d["conditions"]["fixed_path"][key]
    clock = np.array(m["clock"])
    ax.plot(time, clock, color=color, lw=2.8, zorder=3)
    for idx, (b, wanted) in enumerate(zip(d["truth"], targets)):
        arc = b["u"]
        cross_time = np.interp(arc, clock, time)
        assert abs(cross_time - m["matches"][idx]) < .003
        ax.axhline(arc, lw=1, color=neutral, ls=(0,(3, 3)), alpha=.45, zorder=1)
        ax.vlines(wanted, 0, arc, colors=target_color, lw=.9, ls=":", alpha=.6)
        ax.scatter(wanted, arc, marker="D", facecolor="white", edgecolor=target_color, s=60, lw=1.6, zorder=4)
        ax.scatter(cross_time, arc, marker="o", color=color, s=47, edgecolor="white", lw=.9, zorder=5)
        ax.annotate(f"第{'一二'[idx]}弯 {m['matches'][idx]:.1%}", (cross_time, arc),
                    xytext=(6, -17), textcoords="offset points", color=color, fontsize=9.5)
    ax.set(xlim=(-.012, 1.018), ylim=(-.02, 1.05), xlabel="镜头时间", ylabel="已走过的路程占比")
    ax.set_xticks([0,.2,.4,.6,.8,1])
    ax.set_yticks([0,.25,.5,.75,1])
    ax.xaxis.set_major_formatter(PercentFormatter(1, 0))
    ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
    ax.set_axisbelow(True)
    ax.grid(axis="x", alpha=.13)

def symbol(mark, color, open_symbol=False):
    return Line2D([], [], color=color, marker=mark, linestyle="none", markersize=6.5,
                  markerfacecolor="white" if open_symbol else color, markeredgecolor=color)

legend = [
    Line2D([], [], color=neutral, ls="--", lw=1.7), symbol("D", neutral, True),
    symbol("o", "#546872"), symbol("^", "#546872"),
]
fig.legend(legend, ["参考路径", "参考拐角", "20% 时的位置", "80% 时的位置"],
           loc="center right", bbox_to_anchor=(.973, .857), ncol=4, frameon=False,
           handlelength=1.7, columnspacing=1.2, handletextpad=.5, fontsize=9)
fig.legend([symbol("D", target_color, True), symbol("o", "#546872")],
           ["要求到达时间", "实际到达时间"], loc="center right", bbox_to_anchor=(.973, .426),
           ncol=2, frameon=False, handletextpad=.4, columnspacing=1.3, fontsize=9)
fig.text(.08, .029, "上图为相机位置在水平面上的投影，以参考路线三维总长为单位。下图的时间和路程均从镜头起点算起。",
         color="#55626c", fontsize=9)
fig.savefig(out / "actual_two_bends.png", dpi=170)
plt.close(fig)
