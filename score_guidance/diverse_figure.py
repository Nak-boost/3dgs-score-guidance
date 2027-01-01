"""Figure of the varied-chair study. Needs matplotlib."""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .diverse import NEW_KINDS, TRAIN_KINDS
from .diverse_report import load, pick

INK, MUTED, BLUE, ORANGE, GRAY = "#191919", "#666666", "#2a78d6", "#eb6834", "#a8a8a8"


def style(ax, title):
    ax.set_title(title, loc="left", fontsize=12, color=INK)
    ax.grid(axis="y", color="#ececec", lw=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(length=0, colors=INK)
    ax.set_ylabel("新视角误差 ×1000（越低越好）", color=MUTED)


def main(folder):
    plt.rcParams["font.sans-serif"] = [
        "PingFang SC", "Hiragino Sans GB", "Noto Sans CJK SC", "Microsoft YaHei",
    ]
    plt.rcParams["axes.unicode_minus"] = False
    table, _ = load(folder)
    mean = lambda method, kinds: pick(table, method, 1, kinds).mean()  # noqa: E731
    fig, (left, right) = plt.subplots(1, 2, figsize=(12.5, 5), facecolor="white")

    x = (0, 2, 4, 6)
    for kinds, color, name in ((NEW_KINDS, ORANGE, "没练过的变化"), (TRAIN_KINDS, BLUE, "6 种训练用的变化")):
        y = [mean((12, "transformer", k, 0), kinds) for k in x]
        base = mean((12, "none", 0, 0), kinds)
        left.plot(x, y, color=color, lw=2, marker="o", ms=8, mec="white")
        left.axhline(base, color=color, lw=1.5, ls=(0, (4, 3)))
        left.text(6.15, y[-1], name, color=INK, va="center", fontsize=10)
        left.text(8.3, base + 0.12, name + "，不用先验", color=MUTED, ha="right", va="bottom", fontsize=10)
        for a, b in zip(x, y):
            left.annotate(f"{b:.1f}", (a, b), (0, 9), textcoords="offset points",
                          ha="center", color=INK, fontsize=10)
    left.set(xlim=(-0.3, 8.4), ylim=(0, 16), xticks=x)
    left.set_xlabel("训练时加入几种变化（0 = 只有原版椅子）", color=MUTED)
    style(left, "练得越杂，练过的越准；没练过的不变（12 个椭球）")

    series = (("none", 0, GRAY, "不用先验"), ("transformer", 6, BLUE, "神经网络先验"))
    for j, (prior, k, color, name) in enumerate(series):
        y = [mean((n, prior, k, 0), NEW_KINDS) for n in (12, 24, 48)]
        at = [i + (j - 0.5) * 0.36 for i in range(3)]
        right.bar(at, y, 0.34, color=color, label=name)
        for a, b in zip(at, y):
            right.text(a, b + 0.3, f"{b:.1f}", ha="center", color=INK, fontsize=10)
    right.set_xticks(range(3), ["12 个", "24 个", "48 个"])
    right.set(ylim=(0, 21.5))
    right.set_xlabel("每把椅子的椭球数量", color=MUTED)
    right.legend(frameon=False, ncol=2, loc="upper left")
    style(right, "椭球越多，先验的优势越大（没练过的 4 种变化）")
    fig.text(0.01, 0.01, "合成数据，只给 1 张照片；每种变化 100 把椅子、2 组相机。"
             "12/24/48 个椭球的网络分别训练 3/2/1 次。", color=MUTED, fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(Path(folder) / "diverse.png", dpi=160)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/diverse")
