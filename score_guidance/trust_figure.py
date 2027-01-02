"""Draw the main comparison from results/trust. Needs matplotlib (optional)."""

import sys
from pathlib import Path
from statistics import mean

from . import charts
from .trust_study import DEST, load, per_object

ROWS = [
    ("familiar", "熟悉的三类家具"),
    ("familiar_shuffled", "熟悉家具，编号打乱"),
    ("bench_good", "长凳，起点较好"),
    ("ladder_good", "梯子，起点较好"),
    ("bench_poor", "长凳，起点较差"),
    ("ladder_poor", "梯子，起点较差"),
]


def main(source=DEST):
    source = Path(source)
    rows = load(source / "results.csv")
    charts.setup()
    fig, axes = charts.plt.subplots(1, 2, figsize=(7.6, 3.5))
    for ax, n in zip(axes, (1, 2)):
        error = lambda g, m: mean(per_object(rows, g, n, m, "held_mse"))  # noqa: B023, E731
        charts.ratios(
            ax, [(name, *(error(g, m) for m in ("none", "joint", "align_trust"))) for g, name in ROWS],
            "zh", names=n == 1, lim=(0.0035, 200),
        )
        ax.set_title(charts.view(n, "zh"), loc="left", fontsize=9.5, fontweight="medium", pad=17)
    fig.supxlabel("误差是“不用先验”的多少倍（对数轴）", fontsize=7.5, color=charts.MUTED, x=0.59)
    fig.tight_layout(w_pad=1.6, pad=0.4)
    charts.gate_legend(fig, "zh")
    charts.save(fig, source / "comparison.png", 220)


if __name__ == "__main__":
    main(*sys.argv[1:])
