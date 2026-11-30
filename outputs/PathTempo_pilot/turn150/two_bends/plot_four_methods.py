"""Plot four frozen predictions and the bend times on a shared reference route."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter, MaxNLocator


out = Path(__file__).resolve().parent
data = json.loads((out / "four_methods.json").read_text(encoding="utf-8"))
methods = [
    ("ds", "时间 DirSpeed", "#795991"),
    ("ds_retime", "DirSpeed 后调速", "#305c9b"),
    ("arc_rule", "弧长 DirSpeed＋单拐角规则", "#176d87"),
    ("joint", "Path–Tempo 联合学习", "#bc532d"),
]
plt.rcParams.update({"font.family": "Microsoft YaHei", "axes.unicode_minus": False,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#8e9ba5", "xtick.color": "#455563",
                     "ytick.color": "#455563", "font.size": 10})
neutral = "#475563"
ink = "#203444"
fig = plt.figure(figsize=(14.4, 8.6), facecolor="white")
fig.text(.058, .947, "双拐角路线上的四种生成结果", fontsize=22, color=ink, weight="bold")
fig.text(.058, .898, f"DataDoP   {data['clip']}    /    第一弯要求 20%，第二弯要求 80%    /    冻结权重 · 种子 {data['seed']}",
         fontsize=11, color=neutral)
spatial = fig.add_gridspec(1, 4, left=.056, right=.978, bottom=.48, top=.793, wspace=.28)
timing = fig.add_gridspec(1, 2, left=.181, right=.944, bottom=.129, top=.337, wspace=.17)

def projected(poses):
    return np.asarray(poses)[:, [0, 2]] * [1, -1]

ref = projected(data["reference"])
corners = projected([b["xyz"] for b in data["truth"]])
targets = np.asarray(data["targets"])
for col, (name, title, color) in enumerate(methods):
    ax = fig.add_subplot(spatial[0, col])
    pred = data["conditions"]["text_only"][name]
    path = projected(pred["poses"])
    extent = np.vstack((path, ref))
    lo, hi = extent.min(0), extent.max(0)
    center = (lo + hi) / 2
    radius = (hi - lo).max() * .60
    ax.set(xlim=(center[0]-radius, center[0]+radius), ylim=(center[1]-radius, center[1]+radius),
           xlabel="向右 X", aspect="equal")
    if col == 0:
        ax.set_ylabel("向前 −Z")
    ax.set_title(title, color=color, fontsize=12, weight="bold", pad=7)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.grid(True, alpha=.15)
    ax.plot(*ref.T, "--", lw=1.6, color=neutral, zorder=2)
    ax.plot(*path.T, lw=2.5, color=color, zorder=3)
    ax.scatter(0, 0, marker="+", color=ink, s=38, zorder=5)
    ax.scatter(*corners.T, s=37, marker="D", facecolor="white", edgecolor=neutral, zorder=4)
    for i, xy in enumerate(corners, 1):
        ax.annotate(str(i), xy, xytext=(2,5), textcoords="offset points", fontsize=8, color=neutral)
    if pred["measured"]:
        observed = projected([b["xyz"] for b in pred["measured"]])
        ax.scatter(*observed.T, marker="x", color="#211f23", linewidths=1.5, s=43, zorder=5)
    for target, marker in zip(targets, ("o", "^")):
        xy = path[int(round(target*(len(path)-1)))]
        ax.scatter(*xy, marker=marker, color=color, edgecolor="white", lw=1, s=56, zorder=6)

legend = [Line2D([],[], color=neutral, ls="--"), Line2D([],[], color=neutral, lw=2.5)]
for marker in ("D","x","o","^"):
    legend.append(Line2D([], [], color=neutral, marker=marker, ls="",
                         markerfacecolor="white" if marker=="D" else neutral, markersize=6))
fig.legend(legend, ["参考路线", "生成路线", "参考拐角", "生成轨迹检出的拐角", "20% 时的位置", "80% 时的位置"],
           loc="center", bbox_to_anchor=(.52,.848), ncol=6, frameon=False, columnspacing=1.6, handletextpad=.45)
fig.text(.058, .391, "给定相同空间路径后，各组在什么时候过弯？", color=ink, weight="bold", fontsize=15)

for i, target in enumerate(targets):
    ax = fig.add_subplot(timing[0, i])
    ax.set(xlim=(0, 1.02), ylim=(-.55, 3.6), xlabel="镜头时间")
    ax.set_yticks([3,2,1,0], [m[1] for m in methods] if i==0 else [""]*4)
    ax.tick_params(axis="y", length=0, pad=8)
    ax.spines["left"].set_visible(False)
    ax.xaxis.set_major_formatter(PercentFormatter(1, 0))
    ax.set_xticks([0,.2,.4,.6,.8,1])
    ax.grid(axis="y", alpha=.13)
    ax.axvline(target, color=neutral, ls="--", lw=1.4)
    ax.set_title(f"第{'一二'[i]}弯   /   目标 {target:.0%}", fontsize=11, color=ink)
    for row, (key, _, color) in enumerate(methods):
        obs = data["conditions"]["fixed_path"][key]["matches"][i]
        if obs is None:
            continue
        y = 3-row
        ax.plot([obs, target], [y, y], color=color, lw=2, alpha=.36)
        ax.scatter(obs, y, s=46, color=color, edgecolor="white", lw=.8, zorder=4)
        ax.annotate(f"{obs:.1%}", (obs,y), xytext=(7,4), textcoords="offset points",
                    color=color, fontsize=9.5, bbox=dict(facecolor="white",edgecolor="none",pad=.25,alpha=.85))

fig.text(.058,.040, "上图各面板按轨迹范围取景，横纵轴等比例，单位为参考路线总长。下图中，时间 DirSpeed 的进度从其生成轨迹的累计三维路程计算，再应用到参考路径。",
         fontsize=9, color=neutral)
fig.savefig(out / "four_methods.png", dpi=160)
plt.close(fig)
