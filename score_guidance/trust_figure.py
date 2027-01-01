"""Draw the main comparison from results/trust. Needs matplotlib (optional)."""

import sys
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .trust_study import DEST, load, per_object

ROWS = [
    ("familiar", "熟悉物体"),
    ("familiar_shuffled", "熟悉物体，编号打乱"),
    ("bench_good", "陌生：长凳，起点好"),
    ("ladder_good", "陌生：梯子，起点好"),
    ("bench_poor", "陌生：长凳，起点差"),
    ("ladder_poor", "陌生：梯子，起点差"),
]
SERIES = [
    ("none", "只听照片", "#257de0", "s", 0.0),
    ("joint", "总是听 AI", "#f47230", "o", 0.26),
    ("align_trust", "对齐编号 + 可信度开关", "#00b894", "D", -0.26),
]


def main(source=DEST):
    source = Path(source)
    rows = load(source / "results.csv")
    plt.rcParams["font.sans-serif"] = [
        "PingFang SC", "Hiragino Sans GB", "Arial Unicode MS", "Noto Sans CJK SC",
    ]
    fig, axes = plt.subplots(1, 2, figsize=(12, 6.2), sharey=True, facecolor="white")
    for ax, n in zip(axes, (1, 2)):
        for k, (group, _) in enumerate(ROWS):
            y = len(ROWS) - 1 - k
            ax.axhline(y - 0.5, color="#ececec", lw=1, zorder=0)
            for method, _, color, marker, dy in SERIES:
                v = 1000 * mean(per_object(rows, group, n, method, "held_mse"))
                ax.plot(v, y + dy, marker, ms=9, color=color, mec="white", mew=1)
                ax.annotate(
                    f"{v:.3g}", (v, y + dy), xytext=(8, 0),
                    textcoords="offset points", va="center", fontsize=9, color="#666666",
                )
        ax.set_xscale("log")
        ax.margins(x=0.14)
        ax.set_ylim(-0.5, len(ROWS) - 0.5)
        ax.set_yticks(range(len(ROWS)), [r[1] for r in ROWS][::-1], fontsize=11)
        ax.tick_params(length=0, colors="#191919")
        ax.grid(axis="x", color="#ececec", lw=0.8)
        ax.set_axisbelow(True)
        for side in ax.spines.values():
            side.set_visible(False)
        ax.set_title(f"{n} 张输入照片", loc="left", fontsize=12, color="#191919")
        ax.set_xlabel("新视角误差 MSE × 1000（对数刻度，越靠左越好）", color="#666666")
    handles = [
        plt.Line2D([], [], marker=m, ls="", ms=9, color=c, label=label)
        for _, label, c, m, _ in SERIES
    ]
    fig.legend(handles=handles, loc="upper left", ncol=3, frameon=False, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(source / "comparison.png", dpi=160)


if __name__ == "__main__":
    main(*sys.argv[1:])
