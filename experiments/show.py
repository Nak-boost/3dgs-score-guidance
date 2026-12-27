"""Export the trained geometry, a comparison plate and an offline interactive viewer."""

import json
from pathlib import Path

import numpy as np
import torch
from bike import COUNTS, EVAL, render
from fonts import font
from PIL import Image, ImageDraw

from score_guidance.scene import BASIS, HELD

torch.set_num_threads(3)
p = Path("results")
obs = torch.load(p / "inputs.pt", weights_only=True)
states = [torch.load(p / f"n{n}/states.pt", weights_only=True) for n in COUNTS]
geos = [obs["gt"]] + [st["pred"] for st in states]
means = []
for st in states:
    means.append(float(((st["held"] - obs["held"]) ** 2).mean() * 1000))
for k, g in enumerate(geos):
    ref = obs["held"] if k == 0 else states[k - 1]["held"]
    torch.testing.assert_close(render(g, HELD, EVAL), ref)


def encode(g):
    L = torch.einsum("bnk,kij->bnij", g[:, :, 3:], BASIS)
    C = torch.linalg.matrix_exp(L)
    return torch.cat([g[:, :, :3], C.flatten(-2)], 2).tolist()


data = json.dumps(
    dict(objects=[encode(g) for g in geos], means=means), separators=(",", ":")
)
if Path("viewer.html").exists():
    Path("index.html").write_text(
        Path("viewer.html").read_text(encoding="utf8").replace("DATA_HERE", data),
        encoding="utf8",
    )
W = 1610
im = Image.new("RGB", (W, 1084), "#f1f5f5")
d = ImageDraw.Draw(im)


def label(x, y, text, size, color="#172e39", bold=False, anchor="lm"):
    f = font(size, bold)
    d.text((x, y), text, fill=color, font=f, anchor=anchor)


label(43, 54, "高斯数量对自行车重建的影响", 39, bold=True)
label(
    44,
    109,
    "同一对输入图，分别使用三种点数重建。图中固定展示第 1 辆自行车，底部数字为 3 辆车在 4 个留出视角上的平均误差。",
    22,
    "#425e6c",
)
for j, (name, g) in enumerate(
    zip(["目标模型", "12 个高斯", "48 个高斯", "96 个高斯"], geos)
):
    x = 150 + 361 * j
    label(x + 174, 176, name, 27, "#007266" if j == 3 else "#173444", True, "mm")
    for i, (ang, crop) in enumerate(
        [((0, 0), 240), ((135, 28), 254), ((-58, 20), 254)]
    ):
        val = render(g[:1], [ang], 352)[0, 0].clamp(0, 1).numpy()
        tile = Image.fromarray(
            (
                val[:, :, None] * np.array([230, 229, 224]) + np.array([12, 23, 30])
            ).astype("uint8")
        )
        if i == 0:
            tile = tile.crop((0, 56, 352, 56 + crop))
        else:
            canvas = Image.new("RGB", (352, crop), (12, 23, 30))
            canvas.paste(
                tile.crop((0, 15, 352, 335)).resize(
                    (279, crop), Image.Resampling.LANCZOS
                ),
                (36, 0),
            )
            tile = canvas
        y = [208, 457, 722][i]
        im.paste(tile, (x, y))
    label(
        x + 176,
        1023,
        "MSE × 1000" if j == 0 else f"{means[j - 1]:.3f}",
        28,
        "#007266" if j == 3 else "#173444",
        True,
        "mm",
    )
for y, title, sub in [
    (320, "侧视", "补充视角"),
    (582, "135°", "留出视角"),
    (849, "−58°", "留出视角"),
]:
    label(26, y, title, 24, bold=True)
    label(26, y + 35, sub, 18, "#466473")
im.save("comparison.png")
print("Checked", means)
