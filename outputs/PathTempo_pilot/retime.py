"""Apply prescribed timings to the same frozen-model path, then measure the 30-frame output."""
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter


ROOT = Path(__file__).resolve().parent
TEMPOS = ("front_fast", "uniform", "front_slow")
TIME = np.linspace(0, 1, 30)
TARGETS = {"front_fast": 1 - (1 - TIME) ** 2, "uniform": TIME, "front_slow": TIME ** 2}


def arc(points):
    distances = np.r_[0.0, np.linalg.norm(np.diff(points, axis=0), axis=1).cumsum()]
    if distances[-1] < 1e-8:
        raise ValueError("Stationary translation has no normalized arc length.")
    return distances / distances[-1], distances[-1]


def along_path(points, progress):
    u, _ = arc(points)
    distinct = np.r_[True, np.diff(u) > 0]
    return np.stack([np.interp(progress, u[distinct], axis[distinct]) for axis in points.T], axis=-1)


def main():
    probe = json.loads((ROOT / "prompt_results.json").read_text(encoding="utf-8"))
    groups = {}
    for item in probe["rollouts"]:
        if item.get("half_fraction") is not None:
            groups.setdefault((item["geometry"], item["seed"]), {})[item["tempo"]] = np.array(item["xyz"])

    rows = []
    observations = {"direct": {t: [] for t in TEMPOS}, "retimed": {t: [] for t in TEMPOS}}
    for (geometry, seed), by_tempo in groups.items():
        if not all(t in by_tempo for t in TEMPOS):
            continue
        original = by_tempo["uniform"]
        u_grid = np.linspace(0, 1, 101)
        for mode, paths in (("direct", by_tempo), ("retimed", {t: along_path(original, TARGETS[t]) for t in TEMPOS})):
            for t in TEMPOS:
                observed, _ = arc(paths[t])
                observations[mode][t].append(observed)
            fast, slow = paths["front_fast"], paths["front_slow"]
            u_fast, len_fast = arc(fast)
            u_slow, len_slow = arc(slow)
            gaps = np.linalg.norm(along_path(fast, u_grid) - along_path(slow, u_grid), axis=1)
            mean_length = (len_fast + len_slow) / 2
            rows.append(dict(geometry=geometry, seed=seed, mode=mode,
                             fast_half=float(np.interp(0.5, TIME, u_fast)), slow_half=float(np.interp(0.5, TIME, u_slow)),
                             spatial_gap_over_length=float(gaps.mean() / mean_length),
                             endpoint_gap_over_length=float(gaps[-1] / mean_length)))

    if not rows:
        raise ValueError("No matched moving prompt triplets.")
    summary = {}
    for mode in observations:
        subset = [r for r in rows if r["mode"] == mode]
        metrics = ("fast_half", "slow_half", "spatial_gap_over_length", "endpoint_gap_over_length")
        summary[mode] = {k: float(np.mean([r[k] for r in subset])) for k in metrics}
        summary[mode].update(n=len(subset), straddling_half=sum(r["fast_half"] > 0.5 > r["slow_half"] for r in subset))
    output = {"protocol": "Only translation; identical uniform-prompt polyline within each template-seed for postprocessing. Prescribed fast-first and slow-first curves reach 75% and 25% of arc length at half time. Distances measured again on the 30-frame polylines. Model prompts specify direction of the change, not these numbers. All reported path gaps are between fast-first and slow-first.",
              "summary": summary, "pairs": rows}
    (ROOT / "retime_results.json").write_text(json.dumps(output, indent=2, allow_nan=False), encoding="utf-8")

    plt.rcParams.update({"font.family": ["Microsoft YaHei", "DejaVu Sans"], "font.size": 10})
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.9), sharey=True, layout="constrained")
    colors = ("#b64923", "#5b6775", "#147f80")
    labels = ("前快后慢", "匀速", "前慢后快")
    for ax, mode, title in zip(axes, observations, ("只改 GenDoP 的提示词", "在同一条生成路径上指定节奏")):
        ax.axvline(0.5, color="#bec9cf", ls=":", lw=1.2)
        for tempo, color, label in zip(TEMPOS, colors, labels):
            curve = np.mean(observations[mode][tempo], axis=0)
            ax.plot(TIME, curve, color=color, lw=2.2, linestyle="--" if tempo == "uniform" else "-", label=label)
            ax.scatter(0.5, np.interp(0.5, TIME, curve), s=19, color=color, zorder=3)
        ax.set(title=title, xlabel="镜头时间", xlim=(0, 1), ylim=(-0.02, 1.02))
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis="y", alpha=0.18)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("累计走过的路程 / 全程")
    axes[1].legend(frameon=False, loc="lower right")
    fig.savefig(ROOT / "tempo_comparison.png", dpi=165, bbox_inches="tight")
    plt.close(fig)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
