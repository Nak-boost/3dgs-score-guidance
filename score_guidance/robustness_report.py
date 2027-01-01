"""Repair and harm rates of both chair batches, with a figure. Needs matplotlib."""

import csv
import gzip
import math
import sys
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .robustness import CONDITIONS as FIRST
from .robustness import CROOKED, DEST, HARM, METHODS, REPAIR
from .robustness_extra import CONDITIONS as SECOND

LABELS = {
    "familiar": "熟悉的椅子",
    "untied": "深度不跟宽度走",
    "corners": "尺寸取极端组合",
    "seat_turned": "座面换拼法",
    "size_1.5": "尺寸超出 1.5 倍",
    "size_2": "尺寸超出 2 倍",
    "size_3": "尺寸超出 3 倍",
    "crooked_0.10": "歪腿（轻）",
    "crooked_0.20": "歪腿（中）",
    "crooked_0.35": "歪腿（重）",
    "short_leg": "短一条腿",
    "skewed_back": "靠背歪斜",
    "slats": "竖条靠背",
    "armrest": "有扶手",
    "double_back": "前后两个靠背",
    "three_leg": "三条腿",
    "stool": "没有靠背",
}


def wilson(k, n, z=1.96):
    p, c = k / n, 1 + z * z / n
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / c
    mid = (p + z * z / (2 * n)) / c
    return max(0.0, mid - half), min(1.0, mid + half)


def collect(source):
    """Mean over camera rigs and seeds for each chair."""
    cells, legs = {}, {}
    for name in ("results.csv", "extra.csv"):
        path = source / name  # The published copy is compressed.
        with (path.open() if path.exists() else gzip.open(f"{path}.gz", "rt")) as f:
            for r in csv.DictReader(f):
                key = r["condition"], int(r["views"]), r["method"]
                cells.setdefault(key, {}).setdefault(int(r["id"]), []).append(
                    [float(r[k]) for k in ("held_mse", "input_mse", "chamfer", "surprise")]
                )
                if r["condition"] in CROOKED:
                    legs.setdefault(key, []).append(
                        [float(r[k]) for k in
                         ("image_dot", "image_norm", "depth_dot", "depth_norm")]
                    )
    data = {
        key: [[mean(c) for c in zip(*v)] for _, v in sorted(ids.items())]
        for key, ids in cells.items()
    }
    return data, legs


def summarize(source):
    data, legs = collect(source)
    table = []
    for cond in [*FIRST, *SECOND]:
        for n in (1, 2):
            base = [r[0] for r in data[cond, n, "none"]]
            for method in METHODS:
                rows = data[cond, n, method]
                err, count = [r[0] for r in rows], len(rows)
                # A diverged run (nan) is never a repair and always a harm.
                fix = sum(e <= REPAIR * b for e, b in zip(err, base))
                hurt = sum(not e <= HARM * b for e, b in zip(err, base))
                ok = [e for e in err if math.isfinite(e)]
                table.append(
                    dict(
                        condition=cond, views=n, method=method, count=count,
                        held_mse=mean(ok), median=sorted(ok)[len(ok) // 2],
                        input_mse=mean(r[1] for r in rows if math.isfinite(r[1])),
                        chamfer=mean(r[2] for r in rows if math.isfinite(r[2])),
                        surprise=mean(r[3] for r in rows),
                        repair=fix / count, harm=hurt / count,
                        repair_low=wilson(fix, count)[0],
                        repair_high=wilson(fix, count)[1],
                        harm_low=wilson(hurt, count)[0],
                        harm_high=wilson(hurt, count)[1],
                        diverged=count - len(ok),
                    )
                )
    with (source / "summary.csv").open("w", newline="") as f:
        out = csv.DictWriter(f, table[0])
        out.writeheader()
        out.writerows(table)
    with (source / "legs.csv").open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow("condition views method kept_in_image kept_in_depth".split())
        for (cond, n, method), rows in legs.items():
            a, b, c, d = [sum(v for v in col if math.isfinite(v)) for col in zip(*rows)]
            out.writerow([cond, n, method, a / b, c / d])
    return table


def draw(table, path, views=1):
    get = {(r["condition"], r["method"]): r for r in table if r["views"] == views}
    names = list(LABELS)
    plt.rcParams["font.sans-serif"] = [
        "PingFang SC", "Hiragino Sans GB", "Arial Unicode MS", "Noto Sans CJK SC",
    ]
    fig, axes = plt.subplots(1, 2, figsize=(12, 8.4), sharey=True, facecolor="white")
    series = [("net", "小网络", "#f47230", "o", 0.17),
              ("net_trust", "小网络 + 可信度开关", "#257de0", "D", -0.17)]
    for ax, metric, title in zip(
        axes, ("repair", "harm"),
        ("修复率：误差至少减半（越靠右越好）", "帮倒忙率：误差增加超过 10%（越靠左越好）"),
    ):
        for method, label, color, marker, dy in series:
            for i, name in enumerate(names):
                r, y = get[name, method], len(names) - 1 - i + dy
                ax.plot(
                    [100 * r[metric + "_low"], 100 * r[metric + "_high"]], [y, y],
                    color=color, lw=2, alpha=0.35, solid_capstyle="round",
                )
                ax.plot(
                    100 * r[metric], y, marker, ms=8, color=color, mec="white",
                    label=label if i == 0 else None,
                )
        ax.set_xlim(-3, 103)
        ax.set_yticks(range(len(names)), [LABELS[n] for n in names][::-1], fontsize=11)
        ax.set_xticks(range(0, 101, 25), [f"{t}%" for t in range(0, 101, 25)])
        ax.set_title(title, loc="left", fontsize=12, color="#191919")
        ax.grid(color="#ececec", lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, colors="#191919")
        for side in ax.spines.values():
            side.set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", ncol=2, frameon=False, fontsize=11)
    fig.tight_layout(rect=(0, 0.02, 1, 0.95))
    fig.text(0.01, 0.008, f"{views} 张输入照片，默认起点，每种 100 把椅子。横线为 95% 区间。",
             color="#666666", fontsize=9)
    fig.savefig(path, dpi=150)


def main(source=DEST):
    source = Path(source)
    table = summarize(source)
    for n in (1, 2):
        draw(table, source / f"rates_{n}v.png", n)


if __name__ == "__main__":
    main(*sys.argv[1:])
