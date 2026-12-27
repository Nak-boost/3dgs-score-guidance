"""Offline picture plates from saved Adam and neural-prior GN states."""

import argparse
import csv
import json
import math
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from PIL import Image, ImageDraw

from complex_run import load, save_csv
from contrast_extra import EXTRA
from paired_figures import NAMES, heat, txt
from paired_run import COUNT, EVAL, HELD, SHAPES, TEST, render

OUT = Path("contrast")
TIERS = (12, 48, 96)
STEPS = (6, 12, 24)
EPOCHS = (8, 50, 200)
INK = "#112d43"
MUTED = "#526a80"
GREEN = "#00776c"
RED = "#bc4c24"
STEEL = "#3a5990"
SIZE = 256


@dataclass(frozen=True)
class Config:
    cat: str
    t: int = 48
    n: int = 48
    v: int = 1
    e: int = 200
    k: int = 24
    pct: int = 0
    sample: int = 1
    cam: int = 3


def read(path):
    with path.open(encoding="utf-8-sig") as fp:
        return list(csv.DictReader(fp))


@lru_cache(None)
def data():
    return read(Path("samples.csv")) + read(OUT / "extra.csv")


def id_of(r):
    return (
        r["category"],
        *(int(r[k]) for k in ("target", "n", "views", "step")),
        int(r.get("noise_pct", 0)),
        r["method"],
        int(r["epoch"]),
        int(r["seed"]),
        int(r["sample"]),
    )


@lru_cache(None)
def lookup():
    records = [r for r in data() if r["method"] in ("adam", "joint")]
    result = {id_of(r): r for r in records}
    assert len(result) == len(records)
    return result


def metric(cfg, m, s, i):
    key = (
        cfg.cat,
        cfg.t,
        cfg.n,
        cfg.v,
        cfg.k,
        cfg.pct,
        m,
        cfg.e if m == "joint" else 0,
        s,
        i,
    )
    return lookup()[key]


def stats(cfg):
    a = mean(float(metric(cfg, "adam", -1, i)["mse"]) for i in range(1, COUNT + 1))
    b = mean(
        float(metric(cfg, "joint", s, i)["mse"])
        for i in range(1, COUNT + 1)
        for s in (0, 1)
    )
    return a, b, 100 * (1 - b / a)


@lru_cache(16)
def states(path):
    return load(path)


@lru_cache(64)
def geometry(cat, t):
    return SHAPES[cat](t, COUNT, TEST)


def params(c, m):
    if m == "gt":
        pts = geometry(c.cat, c.t)
    else:
        if c.pct or (m == "joint" and c.e != 200 and c.n != 48):
            file = EXTRA / f"{c.cat}_{c.n}_{c.v}_{c.pct}.pt"
        else:
            file = Path("runs") / f"{c.cat}_{c.t}_{c.n}_{c.v}.pt"
        key = (m, -1, 0, c.k) if m == "adam" else (m, 0, c.e, c.k)
        pts = states(file)[key]
    return pts[c.sample - 1 : c.sample]


@lru_cache(145)
def frames(c, m):
    pts = params(c, m)
    return tuple(
        render(pts, [HELD[c.cam - 1]], sz).view(sz, sz).numpy() for sz in (SIZE, EVAL)
    )


def images(c):
    ref, small = frames(replace(c, n=0, v=0, e=0, k=0, pct=0), "gt")
    out = [ref]
    scores = []
    for m, s in [("adam", -1), ("joint", 0)]:
        pred, tiny = frames(replace(c, e=0) if m == "adam" else c, m)
        mse = float(((tiny - small) ** 2).mean() * 1000)
        recorded = float(metric(c, m, s, c.sample)[f"cam{c.cam}"])
        assert math.isclose(mse, recorded, rel_tol=1e-7, abs_tol=1e-10), (
            c,
            m,
            mse,
            recorded,
        )
        scores.append(recorded)
        out.append(pred)
    return out + [abs(ref - p) for p in out[1:]], scores


def fmt(n):
    return f"{n:.3f}" if n >= 0.01 else f"{n:.3g}"


def plate(job):
    name, topic, title, detail, rows = job
    width = 1920
    height = 196 + len(rows) * 280 + 84
    im = Image.new("RGB", (width, height), "white")
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, width, 112], fill=INK)
    txt(d, 38, 55, title, 40, "white", True)
    txt(d, width - 40, 56, detail, 25, "#d8ecef", False, "rm")
    txt(d, 38, 155, "实验条件", 26, INK, True)
    for j, h in enumerate(
        [
            "留出视角真值",
            "传统 · Adam",
            "创新 · 先验 + GN",
            "传统绝对误差",
            "创新绝对误差",
        ]
    ):
        txt(
            d,
            360 + 268 * j,
            155,
            h,
            25,
            [INK, STEEL, GREEN, STEEL, GREEN][j],
            True,
            "mm",
        )
    txt(d, 1742, 143, "本图 MSE × 1000", 24, INK, True, "mm")
    txt(d, 1742, 176, "越低越好", 19, MUTED, False, "mm")
    out = []
    folder = OUT / topic
    folder.mkdir(exist_ok=True)
    for idx, (primary, secondary, c) in enumerate(rows):
        y = 196 + idx * 280
        d.rectangle(
            [24, y, width - 24, y + 272], fill="#f0f4f7" if idx % 2 == 0 else "#f8fafb"
        )
        txt(d, 42, y + 98, primary, 32, INK, True)
        txt(d, 42, y + 154, secondary, 23, MUTED)
        txt(d, 42, y + 199, f"相机 {c.cam}  /  样本 {c.sample:02d}", 19, MUTED)
        tiles, (a, b) = images(c)
        for j, arr in enumerate(tiles):
            pix = (
                heat(arr)
                if j > 2
                else [10, 24, 44] + np.clip(arr[..., None], 0, 1) * [240, 229, 210]
            )
            im.paste(Image.fromarray(pix.astype("uint8")), (232 + 268 * j, y + 8))
        for num, (label, value, color) in enumerate(
            [("传统", a, STEEL), ("创新", b, GREEN)]
        ):
            txt(d, 1612, y + 54 + num * 55, label, 23, color, True)
            txt(d, 1866, y + 54 + num * 55, fmt(value), 30, color, True, "rm")
        d.line([1612, y + 151, 1866, y + 151], fill="#c2d2df", width=2)
        diff = 100 * (1 - b / a)
        txt(
            d,
            1739,
            y + 201,
            ("下降 " if diff >= 0 else "升高 ") + f"{abs(diff):.1f}%",
            29,
            GREEN if diff >= 0 else RED,
            True,
            "mm",
        )
        aa, bb, dd = stats(c)
        out.append(
            dict(
                file=f"{topic}/{name}.png",
                row=idx + 1,
                category=c.cat,
                target=c.t,
                n=c.n,
                views=c.v,
                epoch=c.e,
                step=c.k,
                noise_pct=c.pct,
                sample=c.sample,
                camera=c.cam,
                seed=0,
                adam_image=a,
                joint_image=b,
                drop_image_pct=diff,
                adam_group=aa,
                joint_group=bb,
                drop_group_pct=dd,
            )
        )
    y = height - 44
    txt(d, 39, y, "绝对误差", 21, INK, True)
    txt(d, 144, y, "0", 20)
    bar = heat(np.linspace(0, 0.25, 158)[None, :]).astype("uint8")
    im.paste(Image.fromarray(bar).resize((158, 19)), (169, y - 9))
    txt(d, 337, y, "≥ 0.25", 20)
    txt(
        d,
        width - 39,
        y,
        "创新方法采用去噪网络先验与阻尼 Gauss–Newton 联合更新   ·   种子 0   ·   256² 展示 / 96² 评分",
        22,
        MUTED,
        False,
        "rm",
    )
    im.save(folder / (name + ".png"), compress_level=2)
    return out


TITLES = {
    "budget": "高斯数量",
    "complexity": "目标复杂度",
    "epochs": "先验训练轮数",
    "steps": "重建迭代步数",
    "views": "输入视角数",
    "noise": "观测噪声",
    "camera": "留出相机",
    "sample": "不同测试样本",
    "models": "物体类别",
    "matched": "匹配细节",
}


def jobs():
    for cat, cn in NAMES.items():
        for v in (1, 2):
            c = Config(cat, v=v)
            pref = f"{cat}_v{v}"
            detail = f"{v} 个输入视角   /   训练 200 轮   /   重建 24 步"
            yield (
                pref,
                "budget",
                cn + "   /   重建高斯数",
                f"目标 96 点   /   {detail}",
                [(f"{n} 个", "重建高斯", replace(c, t=96, n=n)) for n in TIERS],
            )
            yield (
                pref,
                "complexity",
                cn + "   /   目标复杂度",
                f"重建 48 点   /   {detail}",
                [
                    (s, f"目标 {t} 点", replace(c, t=t))
                    for t, s in zip(TIERS, ["简化", "中等", "精细"])
                ],
            )
            yield (
                pref,
                "matched",
                cn + "   /   目标与预算同步变化",
                detail,
                [(f"{n} 点", "目标与预算", replace(c, t=n, n=n)) for n in TIERS],
            )
            for k in STEPS:
                yield (
                    f"{pref}_k{k}",
                    "noise",
                    cn + "   /   输入图像加噪",
                    f"目标与重建均 48 点   /   {v} 个输入视角   /   训练 200 轮   /   重建 {k} 步",
                    [
                        (
                            f"σ = {p / 100:.2f}",
                            "高斯噪声" if p else "干净输入",
                            replace(c, k=k, pct=p),
                        )
                        for p in (0, 3, 8)
                    ],
                )
            for n in TIERS:
                cc = replace(c, t=n, n=n)
                pre = f"{pref}_n{n}"
                info = f"目标与重建均 {n} 点   /   {v} 个输入视角"
                for k in STEPS:
                    yield (
                        f"{pre}_k{k}",
                        "epochs",
                        cn + "   /   先验训练轮数",
                        f"{info}   /   重建 {k} 步   /   Adam 不训练先验",
                        [
                            (f"{e} 轮", "网络训练", replace(cc, k=k, e=e))
                            for e in EPOCHS
                        ],
                    )
                for e in EPOCHS:
                    yield (
                        f"{pre}_e{e}",
                        "steps",
                        cn + "   /   重建迭代步数",
                        f"{info}   /   训练 {e} 轮",
                        [(f"{k} 步", "重建迭代", replace(cc, k=k, e=e)) for k in STEPS],
                    )
                yield (
                    pre,
                    "camera",
                    cn + "   /   四个留出视角",
                    f"目标与重建均 {n} 点   /   {detail}",
                    [
                        (f"视角 {i + 1}", f"{az}°  /  {el}°", replace(cc, cam=i + 1))
                        for i, (az, el) in enumerate(HELD)
                    ],
                )
                for lo in (1, 4):
                    yield (
                        f"{pre}_s{lo}",
                        "sample",
                        cn + "   /   测试样本",
                        f"目标与重建均 {n} 点   /   {detail}",
                        [
                            (f"样本 {i:02d}", cn, replace(cc, sample=i))
                            for i in range(lo, lo + 3)
                        ],
                    )
        for n in TIERS:
            for k in STEPS:
                yield (
                    f"{cat}_n{n}_k{k}",
                    "views",
                    cn + "   /   输入视角数",
                    f"目标与重建均 {n} 点   /   训练 200 轮   /   重建 {k} 步",
                    [
                        (f"{v} 张", "输入图像", Config(cat, n, n, v, k=k))
                        for v in (1, 2)
                    ],
                )
    for n in TIERS:
        for v in (1, 2):
            for k in STEPS:
                yield (
                    f"v{v}_n{n}_k{k}",
                    "models",
                    "不同模型   /   传统与创新方法",
                    f"目标与重建均 {n} 点   /   {v} 个输入视角   /   训练 200 轮   /   重建 {k} 步",
                    [
                        (cn, f"{n} 个高斯", Config(cat, n, n, v, k=k))
                        for cat, cn in NAMES.items()
                    ],
                )


def group_job(group):
    torch.set_num_threads(1)
    return [plate(j) for j in group]


def build(workers):
    OUT.mkdir(exist_ok=True)
    extra = [r for path in sorted(EXTRA.glob("*.csv")) for r in read(path)]
    assert len(extra) == 1512, len(extra)
    save_csv(OUT / "extra.csv", extra)
    plates = list(jobs())
    assert len({(p[0], p[1]) for p in plates}) == len(plates)
    group_rows = {}
    index = []
    for name, topic, title, detail, rows in plates:
        for _, _, c in rows:
            key = (c.cat, c.t, c.n, c.v, c.e, c.k, c.pct)
            if key not in group_rows:
                a, b, drop = stats(c)
                group_rows[key] = dict(
                    category=c.cat,
                    target=c.t,
                    n=c.n,
                    views=c.v,
                    epoch=c.e,
                    step=c.k,
                    noise_pct=c.pct,
                    adam_mse=a,
                    joint_mse=b,
                    drop_pct=drop,
                )
        index.append(
            dict(
                file=f"{topic}/{name}.png",
                topic=topic,
                title=title,
                detail=detail,
                cats=sorted({c.cat for _, _, c in rows}),
                views=sorted({c.v for _, _, c in rows}),
                n=sorted({c.n for _, _, c in rows}),
                k=sorted({c.k for _, _, c in rows}),
                e=sorted({c.e for _, _, c in rows}),
            )
        )
    save_csv(OUT / "group.csv", list(group_rows.values()))
    (OUT / "index.json").write_text(
        json.dumps(index, ensure_ascii=False, indent=1), encoding="utf8"
    )
    allrows = []
    with ProcessPoolExecutor(workers) as pool:
        for batch in pool.map(
            group_job, [plates[i : i + 8] for i in range(0, len(plates), 8)]
        ):
            allrows.extend(sum(batch, []))
            print(len(allrows), "picture rows", flush=True)
    save_csv(OUT / "comparisons.csv", allrows)
    print(len(index), "figures", len(group_rows), "settings", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=3)
    build(parser.parse_args().workers)
