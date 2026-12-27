"""Render measured comparisons, with a common error palette and no sample selection."""

from pathlib import Path
from statistics import mean

import numpy as np
import torch
from PIL import Image, ImageDraw

from complex_run import load
from fonts import font
from paired_run import (
    CELLS,
    COUNT,
    EPOCHS,
    EVAL,
    HELD,
    METHODS,
    RETEST,
    RETEST_METHODS,
    SEEN,
    SHAPES,
    SIZE,
    TEST,
    render,
)

FIG = Path("figures")
LABEL = dict(
    adam="Adam",
    adam_prior="Adam + 网络",
    gn="仅 GN",
    joint="网络 + GN",
    gaussian="解析 + GN",
    adam_gauss="Adam + 解析",
    projected="Adam + 投影",
)
NAMES = dict(bicycle="自行车", airplane="客机", building="楼阁")
INK, DIM, TEAL = "#142f45", "#52687a", "#00796d"
COL = dict(
    adam="#687d94", adam_prior="#c36a27", gn="#3458b2", joint=TEAL, gaussian="#7d4c9c"
)
BG = "#f1f5f8"


def txt(d, x, y, s, size=24, c=INK, b=False, a="lm"):
    d.text((x, y), str(s), fill=c, font=font(size, b), anchor=a)


def heat(err):
    z = np.clip(err / 0.25, 0, 1)
    palette = np.array(
        [[10, 24, 44], [84, 48, 118], [195, 55, 88], [249, 133, 58], [255, 243, 150]]
    )
    return np.stack([np.interp(z, np.linspace(0, 1, 5), c) for c in palette.T], axis=-1)


def tile(img, x, y, a, sz, err=False):
    arr = heat(a) if err else [10, 24, 44] + a[..., None] * [240, 229, 210]
    img.paste(
        Image.fromarray(arr.astype("uint8")).resize((sz, sz), Image.Resampling.BICUBIC),
        (x, y),
    )


def compare(t, n, v, retest=False):
    methods = (
        RETEST_METHODS if retest else (*METHODS, *(["gaussian"] if n == t else []))
    )
    w = 60 + 214 * (2 + len(methods))
    img = Image.new("RGB", (w, 1430), "white")
    d = ImageDraw.Draw(img)
    txt(
        d,
        34,
        42,
        ("独立复验" if retest else "主测试集")
        + "   /   "
        + f"目标 {t} 点，重建 {n} 点    ·    {v} 个输入视角",
        34,
        INK,
        True,
    )
    txt(d, w - 35, 44, "样本 01    /    24 步    /    留出相机 3", 23, DIM, False, "rm")
    for j, title in enumerate(["观测图", "新视角真值"] + [LABEL[m] for m in methods]):
        txt(
            d,
            137 + 214 * j,
            106,
            title,
            25,
            COL.get(methods[j - 2], INK) if j >= 2 else INK,
            True,
            "mm",
        )
    for i, (cat, gen) in enumerate(SHAPES.items()):
        y = 140 + i * 404
        x = 35
        gt = gen(t, COUNT, RETEST if retest else TEST)[:1]
        inputs = render(gt, SEEN[:v], SIZE)[0].view(v, SIZE, SIZE).numpy()
        ref = render(gt, [HELD[2]], EVAL).view(EVAL, EVAL).numpy()
        d.rectangle([26, y - 8, w - 26, y + 384], fill=BG)
        tile(img, x, y, inputs[0], 204)
        if v == 2:
            tile(img, x + 26, y + 214, inputs[1], 150)
        else:
            txt(d, x + 102, y + 272, NAMES[cat], 30, INK, True, "mm")
            txt(d, x + 102, y + 320, "单视角", 23, DIM, False, "mm")
        tile(img, x + 214, y, ref, 204)
        if v == 2:
            txt(d, x + 316, y + 246, NAMES[cat], 28, INK, True, "mm")
        txt(d, x + 418, y + 294, "绝对误差   →", 22, DIM, False, "rm")
        txt(d, x + 418, y + 352, "MSE × 1000   →", 20, DIM, False, "rm")
        name = f"{cat}_{t}_{n}_{v}.pt"
        states = load(Path("retest" if retest else "runs") / name)
        if not retest and t == n:
            states.update(load(Path("analytic") / name))
        for j, m in enumerate(methods):
            left = x + 214 * (j + 2)
            key = (m, 0, 200, 24) if m in ("adam_prior", "joint") else (m, -1, 0, 24)
            pred = render(states[key][:1], [HELD[2]], EVAL).view(EVAL, EVAL).numpy()
            err = abs(pred - ref)
            tile(img, left, y, pred, 204)
            tile(img, left + 39, y + 210, err, 126, True)
            txt(
                d,
                left + 102,
                y + 358,
                f"{(err**2).mean() * 1000:.4f}",
                22,
                INK,
                True,
                "mm",
            )
    txt(d, 35, 1382, "绝对误差", 23, INK, True)
    txt(d, 156, 1382, "0", 20)
    tilebar = heat(np.linspace(0, 0.25, 240)[None, :]).astype("uint8")
    img.paste(Image.fromarray(tilebar).resize((240, 22)), (184, 1371))
    txt(d, 438, 1382, "≥ 0.25", 20)
    txt(
        d,
        w - 34,
        1382,
        ("解析先验由训练集协方差确定" if retest else "网络取种子 0、第 200 轮")
        + "    ·    数字仅对应图中视角",
        22,
        DIM,
        False,
        "rm",
    )
    img.save(FIG / f"{'test' if retest else 'view'}_{t}_{n}_{v}.png")


def score(data, m, v, t=0, n=0, k=24, e=200, key="mse"):
    return mean(
        r[key]
        for r in data
        if r["method"] == m
        and r["views"] == v
        and r["epoch"] in (0, e)
        and r["step"] == k
        and ((r["target"], r["n"]) == (t, n) if t else r["target"] == r["n"])
    )


def curves(rows):
    im = Image.new("RGB", (1660, 1070), "white")
    d = ImageDraw.Draw(im)
    txt(d, 32, 44, "高斯预算、训练轮数与重建步数", 35, INK, True)
    txt(d, 1620, 44, "四个新视角的平均 MSE × 1000  ↓", 25, DIM, False, "rm")
    for i, m in enumerate(METHODS):
        x = 210 + i * 350
        d.line((x, 112, x + 64, 112), fill=COL[m], width=6)
        txt(d, x + 78, 110, LABEL[m], 26, INK, True)
    titles = [
        "重建高斯数  ·  目标 96 点",
        "网络训练轮数  ·  48 → 48",
        "重建步数  ·  三档匹配均值",
    ]
    for col, xs in enumerate([[12, 48, 96], EPOCHS, [6, 12, 24]]):
        for v in [1, 2]:
            x, y = 20 + col * 547, 155 + (v - 1) * 452
            d.rounded_rectangle([x, y, x + 524, y + 435], 15, fill=BG)
            txt(
                d,
                x + 23,
                y + 38,
                ("单" if v == 1 else "双") + "视角  /  " + titles[col],
                23,
                INK,
                True,
            )

            def point(m, p):
                args = [(96, p, 24, 200), (48, 48, 24, p), (0, 0, p, 200)][col]
                return score(rows, m, v, *args)

            values = [[point(m, p) for p in xs] for m in METHODS]
            peak = np.ceil(max(map(max, values)) * 1.04)
            floor = max(0, np.floor(min(map(min, values)) - 0.1))
            for j in range(5):
                yy = y + 85 + 70 * j
                d.line([x + 84, yy, x + 488, yy], fill="#cfdae3", width=2)
                txt(
                    d,
                    x + 72,
                    yy,
                    f"{peak - (peak - floor) * j / 4:g}",
                    20,
                    DIM,
                    False,
                    "rm",
                )
            for i, p in enumerate(xs):
                txt(d, x + 102 + i * 184, y + 395, p, 23, INK, True, "mm")
            for m, vs in zip(METHODS, values):
                pts = [
                    (x + 102 + i * 184, y + 365 - 280 * (p - floor) / (peak - floor))
                    for i, p in enumerate(vs)
                ]
                d.line(pts, fill=COL[m], width=5)
                for a, b in pts:
                    d.ellipse(
                        [a - 8, b - 8, a + 8, b + 8],
                        fill=COL[m],
                        outline="white",
                        width=2,
                    )
    txt(
        d,
        30,
        1041,
        "横轴为离散检查点。各图纵轴范围不同。中列无网络的两条线为固定参照，右列网络均训练 200 轮。",
        22,
        DIM,
    )
    im.save(FIG / "curves.png")


def ablations(effects):
    img = Image.new("RGB", (1620, 930), "white")
    d = ImageDraw.Draw(img)
    txt(d, 48, 62, "先验与求解器各自带来多少改善？", 43, INK, True)
    txt(
        d,
        48,
        132,
        "留出视角 MSE 相对降幅    /    24 步重建    /    去噪网络训练 200 轮",
        26,
        DIM,
    )
    for x, c, s in [(1120, TEAL, "单视角"), (1350, "#3d58b1", "双视角")]:
        d.rectangle([x, 51, x + 35, 74], fill=c)
        txt(d, x + 53, 61, s, 28, INK, True)
    pairs = [
        ("固定 Adam，加网络先验", "adam", "adam_prior"),
        ("固定 GN，加网络先验", "gn", "joint"),
        ("无网络，Adam 换为 GN", "adam", "gn"),
        ("有网络，改为联合更新", "adam_prior", "joint"),
        ("完整方法对比传统基线", "adam", "joint"),
    ]
    for i, (title, base, variant) in enumerate(pairs):
        y = 290 + i * 117
        if i % 2 == 0:
            d.rectangle([36, y - 56, 1584, y + 56], fill=BG)
        txt(d, 56, y - 18, title, 27, INK, True)
        txt(d, 56, y + 24, LABEL[base] + "  →  " + LABEL[variant], 22, DIM)
    for tick in range(-20, 51, 10):
        x = 778 + tick * 14
        d.line(
            (x, 227, x, 818),
            fill="#81939e" if tick == 0 else "#d2dce4",
            width=3 if tick == 0 else 2,
        )
        txt(d, x, 201, f"{tick}%", 22, DIM, False, "mm")
    for i, (_, base, variant) in enumerate(pairs):
        for v, c in [(1, TEAL), (2, "#3d58b1")]:
            val = next(
                r["drop_pct"]
                for r in effects
                if r["target"] == 0
                and r["views"] == v
                and r["base"] == base
                and r["variant"] == variant
            )
            x = 778 + 14 * val
            y = 290 + i * 117 + (-20 if v == 1 else 20)
            d.rectangle([min(x, 778), y - 13, max(x, 778), y + 13], fill=c)
            txt(
                d,
                x + (12 if val >= 0 else -12),
                y,
                f"{val:+.1f}%",
                23,
                c,
                True,
                "lm" if val >= 0 else "rm",
            )
    txt(
        d,
        48,
        875,
        "零线左侧表示误差升高。三类物体各 6 件，12、48、96 点匹配条件等权平均。GN 为阻尼 Gauss–Newton。",
        24,
        DIM,
    )
    img.save(FIG / "ablations.png")


def figures(rows):
    torch.set_num_threads(2)
    FIG.mkdir(exist_ok=True)
    curves(rows)
    for t, n in CELLS:
        for v in [1, 2]:
            compare(t, n, v)
            if t == n and n != 12:
                compare(t, n, v, True)
