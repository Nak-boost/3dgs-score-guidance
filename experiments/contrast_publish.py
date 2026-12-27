"""Build group charts and a self-contained, filterable index of local PNGs."""

from dataclasses import replace
import json
from pathlib import Path
from shutil import copyfile

from PIL import Image, ImageDraw

from contrast_atlas import (
    Config,
    EPOCHS,
    GREEN,
    INK,
    MUTED,
    NAMES,
    OUT,
    STEEL,
    STEPS,
    TIERS,
    TITLES,
    fmt,
    read,
    stats,
    txt,
)


def charts():
    for n in TIERS:
        c = Config("bicycle", n, n)
        yield (
            f"epochs_{n}",
            "先验训练轮数",
            f"目标与重建均 {n} 点   /   重建 24 步",
            [(f"{e} 轮", replace(c, e=e)) for e in EPOCHS],
        )
        yield (
            f"steps_{n}",
            "重建迭代步数",
            f"目标与重建均 {n} 点   /   训练 200 轮",
            [(f"{k} 步", replace(c, k=k)) for k in STEPS],
        )
    c = Config("bicycle")
    yield (
        "budget",
        "重建高斯数",
        "目标 96 点   /   训练 200 轮   /   重建 24 步",
        [(f"{n} 点", replace(c, t=96, n=n)) for n in TIERS],
    )
    yield (
        "complexity",
        "目标复杂度",
        "重建 48 点   /   训练 200 轮   /   重建 24 步",
        [(f"{t} 点", replace(c, t=t)) for t in TIERS],
    )
    yield (
        "matched",
        "目标与重建点数同步变化",
        "训练 200 轮   /   重建 24 步",
        [(f"{n} 点", replace(c, t=n, n=n)) for n in TIERS],
    )
    yield (
        "noise",
        "输入噪声标准差",
        "目标与重建均 48 点   /   训练 200 轮   /   重建 24 步",
        [(f"{p / 100:.2f}", replace(c, pct=p)) for p in (0, 3, 8)],
    )


def chart(name, title, detail, points):
    im = Image.new("RGB", (1920, 1120), "white")
    d = ImageDraw.Draw(im)
    txt(d, 50, 64, "分组均值   /   " + title, 43, INK, True)
    txt(d, 50, 135, detail, 26, MUTED)
    for x, color, label in [
        (1180, STEEL, "传统 · Adam"),
        (1500, GREEN, "创新 · 先验 + GN"),
    ]:
        d.rectangle([x, 52, x + 45, 76], fill=color)
        txt(d, x + 62, 62, label, 27, color, True)
    txt(d, 1866, 137, "留出视角 MSE × 1000    ↓", 27, MUTED, True, "rm")
    for col, (cat, cn) in enumerate(NAMES.items()):
        for v in (1, 2):
            x, y = 40 + 620 * col, 188 + (v - 1) * 426
            d.rounded_rectangle([x, y, x + 599, y + 402], radius=12, fill="#f0f4f7")
            txt(
                d,
                x + 27,
                y + 44,
                cn + "   /   " + ("单视角" if v == 1 else "双视角"),
                30,
                INK,
                True,
            )
            seq = [(s, *stats(replace(c, cat=cat, v=v))[:2]) for s, c in points]
            peak = max(max(a, b) for _, a, b in seq)
            for i, (s, a, b) in enumerate(seq):
                yy = y + 128 + 103 * i
                txt(d, x + 26, yy, s, 25, INK, True)
                d.line([x + 135, yy - 39, x + 135, yy + 39], fill="#a9baca", width=2)
                for j, (val, color) in enumerate([(a, STEEL), (b, GREEN)]):
                    cy = yy - 19 + 38 * j
                    d.rectangle(
                        [x + 136, cy - 12, x + 136 + 345 * val / peak, cy + 12],
                        fill=color,
                    )
                    txt(d, x + 572, cy, fmt(val), 23, color, True, "rm")
    txt(
        d,
        48,
        1072,
        "每组 6 个测试物体、4 台留出相机。创新方法取两个网络种子的均值。各面板从零起算并独立缩放，跨面板请比较数值。",
        24,
        MUTED,
    )
    im.save(OUT / "charts" / (name + ".png"))
    return dict(
        file="charts/" + name + ".png",
        title="分组均值   /   " + title,
        detail=detail,
        topic="charts",
        cats=list(NAMES),
        views=[1, 2],
        n=sorted({c.n for _, c in points}),
        k=sorted({c.k for _, c in points}),
        e=sorted({c.e for _, c in points}),
    )


def main():
    (OUT / "charts").mkdir(exist_ok=True)
    plots = [chart(*spec) for spec in charts()]
    photos = json.loads((OUT / "index.json").read_text(encoding="utf8"))
    rows = read(OUT / "comparisons.csv")
    assert (
        len(photos) == 243 and len(rows) == 720 and len(read(OUT / "group.csv")) == 216
    )
    order = [
        "models",
        "budget",
        "complexity",
        "epochs",
        "steps",
        "views",
        "noise",
        "matched",
        "camera",
        "sample",
    ]
    photos.sort(
        key=lambda r: (
            order.index(r["topic"]),
            24 not in r["k"],
            200 not in r["e"],
            48 not in r["n"],
        )
    )
    entries = photos + plots
    for item in entries:
        rr = [r for r in rows if r["file"] == item["file"]]
        item["rows"] = [
            [
                NAMES[r["category"]],
                int(r["target"]),
                int(r["n"]),
                int(r["views"]),
                int(r["epoch"]),
                int(r["step"]),
                int(r["noise_pct"]) / 100,
                fmt(float(r["adam_group"])),
                fmt(float(r["joint_group"])),
                round(float(r["drop_group_pct"]), 1),
            ]
            for r in rr
        ]
        assert item["topic"] == "charts" or rr
    for p in ["samples.csv", "config.json"]:
        copyfile(p, OUT / p)
    labels = {k: TITLES[k] for k in order}
    labels["charts"] = "分组均值"
    html = Path(__file__).with_name("contrast.html").read_text(encoding="utf-8-sig")
    for key, obj in [("ENTRIES", entries), ("LABELS", labels)]:
        html = html.replace("/*" + key + "*/", json.dumps(obj, ensure_ascii=False))
    (OUT / "index.html").write_text(html, encoding="utf8")
    copyfile(Path(__file__).with_name("contrast.md"), OUT / "README.md")
    print("Gallery", len(entries))


if __name__ == "__main__":
    main()
