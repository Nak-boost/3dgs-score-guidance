"""Repair and harm rates of both chair batches, with a figure. Needs matplotlib."""

import csv
import gzip
import math
import sys
from pathlib import Path
from statistics import mean

from . import charts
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
GROUPS = (
    ("训练过", ["familiar"]),
    ("比例变化", ["untied", "corners", "size_1.5", "size_2", "size_3", "short_leg"]),
    ("歪斜", ["crooked_0.10", "crooked_0.20", "crooked_0.35", "skewed_back"]),
    ("换了拼法", ["seat_turned", "slats", "armrest", "double_back", "three_leg", "stool"]),
)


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
    get = {(r["condition"], r["views"], r["method"]): r for r in table}
    charts.setup()
    fig, ax = charts.plt.subplots(figsize=(5.2, 5.0))
    fig.subplots_adjust(0, 0, 1, 1)
    groups = [(title, [(n, LABELS[n]) for n in names]) for title, names in GROUPS]
    charts.rate_table(ax, get, groups, "zh", (views,))
    charts.save(fig, path, 220)


def main(source=DEST):
    source = Path(source)
    table = summarize(source)
    for n in (1, 2):
        draw(table, source / f"rates_{n}v.png", n)


if __name__ == "__main__":
    main(*sys.argv[1:])
