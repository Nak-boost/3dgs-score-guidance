"""Figure of the varied-chair study. Needs matplotlib."""

import sys
from pathlib import Path

from . import charts
from .diverse import NEW_KINDS, TRAIN_KINDS
from .diverse_report import load, pick


def main(folder):
    charts.setup()
    table, _ = load(folder)
    fig, axes = charts.plt.subplots(2, 2, figsize=(7.6, 6.6))
    fig.subplots_adjust(0.07, 0.07, 0.99, 0.92, wspace=0.16, hspace=0.62)
    for col, (n, tall, step) in enumerate(((1, 16, 5), (2, 2.5, 0.5))):
        mean = lambda method, kinds: pick(table, method, n, kinds).mean()  # noqa: B023, E731
        xs = (0, 2, 4, 6)
        charts.variety(
            axes[0, col], xs,
            [(c, [mean((12, "transformer", k, 0), kinds) for k in xs], mean((12, "none", 0, 0), kinds))
             for c, kinds in ((charts.CLAY, NEW_KINDS), (charts.NAVY, TRAIN_KINDS))],
            "zh", tall, step, below=n == 2,
        )
        sizes, top = (12, 24, 48), (22, 2.8)[col]
        charts.columns(
            axes[1, col], list(map(str, sizes)), [mean((k, "none", 0, 0), NEW_KINDS) for k in sizes],
            [mean((k, "transformer", 6, 0), NEW_KINDS) for k in sizes], "zh", top, step, n,
        )
        for ax, name in zip(axes[:, col], ("实验四", "实验五")):
            ax.set_title(f"{name} · {charts.view(n, 'zh')}", loc="left", fontsize=9.5, fontweight="medium", pad=9)
    for ax in axes[:, 0]:
        ax.set_ylabel("新视角误差 ×1000")
    charts.variety_legend(fig, "zh", 0.965)
    charts.column_legend(fig, "zh", 0.455)
    charts.save(fig, Path(folder) / "diverse.png", 220)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/diverse")
