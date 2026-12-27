"""Verify the paired scores, save comparison sheets and embed all fitted geometry."""

import csv
import json
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from complex_run import BUDGETS, NETWORK_SEEDS, ROOT, SHAPES, TEST, load
from fonts import font
from PIL import Image, ImageDraw

from score_guidance.figures import heat
from score_guidance.scene import BASIS, HELD, camera

NAMES = {"bicycle": "自行车", "airplane": "飞机", "building": "建筑物"}
ANGLES = {"bicycle": (0, 0), "airplane": (30, 53), "building": (30, 14)}
FIG = Path("figures")
INK = "#162e40"
MUTED = "#466378"
TEAL = "#006e66"
PAPER = "#f5f8f9"
DARK = "#102536"


def encode(g):
    L = torch.einsum("bnk,kij->bnij", g[:, :, 3:], BASIS)
    C = torch.linalg.matrix_exp(L)
    return torch.cat([g[:, :, :3], C.flatten(-2)], 2).numpy()


def view(model, cam, size):
    """Project a single saved geometry with the repository's orthographic camera."""
    P = camera(*cam).numpy()
    centers = model[:, :3] @ P.T
    cov = P @ model[:, 3:].reshape(-1, 3, 3) @ P.T
    inv = np.linalg.inv(cov)
    u = (np.arange(size) + 0.5) * 2 / size - 1
    field = np.ones((size, size))
    for (x, y), A in zip(centers, inv):
        dx = u[None, :] - x
        dy = -u[:, None] - y
        e = A[0, 0] * dx**2 + (A[0, 1] + A[1, 0]) * dx * dy + A[1, 1] * dy**2
        field *= 1 - 0.94 * np.exp(-0.5 * e)
    return 1 - field


def panel(w, h):
    im = Image.new("RGB", (w, h), PAPER)
    d = ImageDraw.Draw(im)

    def label(x, y, text, size=24, color=INK, bold=False, anchor="lm"):
        d.text((x, y), text, fill=color, font=font(size, bold), anchor=anchor)

    d.rectangle((0, 0, w, 119), fill=DARK)
    return im, d, label


def gray(t):
    return Image.fromarray(
        np.uint8(
            np.clip(np.asarray(t), 0, 1)[:, :, None] * [227, 229, 223] + [12, 23, 31]
        )
    )


def sheet(folder, cat, sample, seed, src, states):
    im, d, label = panel(1480, 2150)
    label(
        42,
        46,
        f"{NAMES[cat]}    /    样本 {sample + 1:02}    /    模型种子 {seed}",
        35,
        "white",
        True,
    )
    label(
        44,
        93,
        "同一对输入图，四档高斯预算。每行数字为当前视角的 MSE × 1000，越低越好。",
        22,
        "#bfd8de",
    )
    for i in [0, 1]:
        im.paste(gray(src["inputs"][sample, i]).resize((160, 160)), (45 + 180 * i, 144))
        label(125 + 180 * i, 325, f"输入 {i + 1}", 19, MUTED, anchor="mm")
    label(460, 180, "误差图的颜色", 25, INK, True)
    label(
        460,
        226,
        "颜色越亮，重建像素与目标的差异越大。所有图片采用同一色标。",
        21,
        MUTED,
    )
    im.paste(heat(np.tile(np.linspace(0, 1, 501) ** 2, (18, 1))), (460, 260))
    for t in [0, 0.01, 0.04, 0.16, 0.36, 0.64, 1]:
        label(460 + 500 * t**0.5, 302, f"{t:g}", 17, MUTED, anchor="mm")
    x0 = 170
    for j, title in enumerate(["目标图"] + [f"{n} 点" for n in BUDGETS]):
        label(x0 + 256 * j + 96, 375, title, 25, TEAL if j else INK, True, "mm")
    for k, (a, e) in enumerate(HELD):
        y = 405 + k * 434
        label(30, y + 44, f"留出 {k + 1}", 23, INK, True)
        label(30, y + 92, f"方位 {a}°", 18, MUTED)
        label(30, y + 124, f"俯仰 {e}°", 18, MUTED)
        target = src["held"][sample, k]
        im.paste(gray(target), (x0, y))
        label(x0 + 96, y + 293, "绝对误差 →", 21, MUTED, anchor="mm")
        for j, st in enumerate(states):
            x = x0 + (j + 1) * 256
            pred = st["held"][sample, k]
            err = (target - pred).abs()
            im.paste(gray(pred), (x, y))
            im.paste(heat(err.numpy()), (x, y + 198))
            label(
                x + 96,
                y + 411,
                f"{float(err.square().mean() * 1000):.4f}",
                22,
                TEAL,
                True,
                "mm",
            )
        d.line((30, y + 429, 1440, y + 429), "#c9d8db", 2)
    im.save(folder / f"sample_{sample + 1}_seed{seed}.png")


def overview(pack):
    im, d, label = panel(1900, 1460)
    label(47, 45, "高斯数量如何影响重建细节？", 38, "white", True)
    label(
        49,
        92,
        "每类展示样本 01、种子 0 的补充视角。下方分数为 3 个样本、2 个种子、4 个留出视角的平均 MSE × 1000。",
        23,
        "#c5dfe1",
    )
    xs = [178 + 342 * i for i in range(5)]
    for x, name in zip(xs, ["目标 · 192 点"] + [f"{n} 点重建" for n in BUDGETS]):
        label(x + 163, 170, name, 26, INK, True, "mm")
    for j, cat in enumerate(SHAPES):
        info = pack[cat]
        y = 210 + j * 405
        label(34, y + 130, NAMES[cat], 31, INK, True)
        a, e = ANGLES[cat]
        label(35, y + 183, f"方位 {a}°", 19, MUTED)
        label(35, y + 216, f"俯仰 {e}°", 19, MUTED)
        models = [info["gt"][0]] + [line[0] for line in info["seeds"][0]]
        values = info["scores"]
        for i, (x, g) in enumerate(zip(xs, models)):
            im.paste(gray(view(np.array(g), (a, e), 326)), (x, y))
            best = i > 0 and values[i - 1] == min(values)
            label(
                x + 163,
                y + 358,
                "参考模型" if not i else f"{values[i - 1]:.3f}",
                23 if not i else 28,
                TEAL if best else MUTED,
                best,
                "mm",
            )
        d.line((32, y + 388, 1868, y + 388), "#c9d8db", 2)
    im.save(FIG / "overview.png")


def check():
    torch.set_num_threads(2)
    pack = {}
    with Path("summary.csv").open() as f:
        rows = list(csv.DictReader(f))
    with Path("samples.csv").open() as f:
        records = list(csv.DictReader(f))
    assert len(rows) == 12 and len(records) == 72
    for cat, gen in SHAPES.items():
        folder = FIG / cat
        folder.mkdir(exist_ok=True, parents=True)
        src = load(ROOT / cat / "inputs.pt")
        torch.testing.assert_close(src["gt"], gen(192, TEST, 67100))
        geometry = encode(src["gt"])
        info = dict(gt=geometry.tolist(), seeds=[], scores=[], angle=ANGLES[cat])
        for seed in NETWORK_SEEDS:
            states = []
            for n in BUDGETS:
                path = ROOT / cat / f"n{n}"
                sub = path / f"seed{seed}"
                st = load(sub / "states.pt")
                assert st["pred"].shape == (TEST, n, 9)
                assert load(sub / "model.pt")["0.weight"].shape == (192, 9 * n + 1)
                if seed == 0:
                    torch.testing.assert_close(
                        load(path / "train.pt"), gen(n, 512, 4388)
                    )
                with (sub / "loss.csv").open() as f:
                    assert len(list(csv.DictReader(f))) == 1600
                rec = [
                    r
                    for r in records
                    if r["category"] == cat
                    and int(r["gaussians"]) == n
                    and int(r["seed"]) == seed
                ]
                assert [int(r["sample"]) for r in rec] == list(range(TEST))
                err = (st["held"] - src["held"]).square().mean((-1, -2)) * 1000
                inp = (st["fit"] - src["inputs"]).square().mean((1, 2, 3)) * 1000
                for k, r in enumerate(rec):
                    np.testing.assert_allclose(
                        float(r["input_mse_x1000"]), inp[k], atol=1e-11
                    )
                    np.testing.assert_allclose(
                        float(r["held_mse_x1000"]), err[k].mean(), atol=1e-11
                    )
                    np.testing.assert_allclose(
                        [float(r[f"held_{j + 1}"]) for j in range(4)],
                        err[k],
                        atol=1e-11,
                    )
                # Check a rotated sample and camera against independent NumPy projection.
                k = (seed + BUDGETS.index(n)) % TEST
                j = BUDGETS.index(n)
                np.testing.assert_allclose(
                    view(encode(st["pred"])[k], HELD[j], 192),
                    st["held"][k, j],
                    atol=1e-8,
                )
                states.append(st)
            info["seeds"].append([encode(st["pred"]).tolist() for st in states])
            for i in range(TEST):
                sheet(folder, cat, i, seed, src, states)
        for n in BUDGETS:
            v = mean(
                float(r["held_mse_x1000"])
                for r in records
                if r["category"] == cat and int(r["gaussians"]) == n
            )
            ref = next(
                r for r in rows if r["category"] == cat and int(r["gaussians"]) == n
            )
            np.testing.assert_allclose(v, float(ref["held_mse_x1000"]), atol=1e-11)
            info["scores"].append(v)
        pack[cat] = info
        print(cat, info["scores"], flush=True)
    overview(pack)
    template = (
        Path(__file__).with_name("complex_viewer.html").read_text(encoding="utf8")
    )
    Path("index.html").write_text(
        template.replace(
            "DATA_HERE", json.dumps(pack, separators=(",", ":"), allow_nan=False)
        ),
        encoding="utf8",
    )
    print("Verified 72 reconstructions, 288 evaluation views and 24 checkpoints.")


if __name__ == "__main__":
    check()
