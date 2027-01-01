"""Pictures of the varied chairs and of typical reconstructions.

On a GPU:        python -m score_guidance.diverse_gallery solve SPLIT
With matplotlib: python -m score_guidance.diverse_gallery draw SPLIT
"""

import sys
from pathlib import Path

import numpy as np
import torch

from . import diverse as d
from .diverse_study import COUNT, STEPS, TOTAL, Bench, dataset
from .experiment import RIGS
from .scene import HELD

DEST = Path("results/diverse")
KINDS = ["plain"] + d.TRAIN_KINDS + d.NEW_KINDS
NAMES = dict(zip(KINDS, [
    "原版", "歪腿", "靠背侧歪", "短腿", "整体尺寸", "横条翘起", "前腿外张",
    "靠背扭转", "座面倾斜", "整体侧倾", "靠背后仰",
]))
SHOW = ["plain", "crooked", "seat_tilt", "twist_back", "lean", "recline"]
SIZE = 96


def solve(split):
    """Retrain seed 0 and keep, per kind, the chair with the median error."""
    torch.backends.cuda.matmul.allow_tf32 = False
    mean = d.chairs("plain", 4096, 100000, split).mean(0)
    scene, sharp = d.Scene(mean, "cuda"), d.Scene(mean, "cuda", size=SIZE)
    torch.manual_seed(0)
    data = torch.cat(dataset(scene, split, 6, 110000, TOTAL))
    model, loss = d.train(d.Transformer(12 * split), data, STEPS, seed=0)
    print("loss", loss)
    rig = next(iter(RIGS))
    views = [RIGS[rig][0], HELD[0], HELD[-1]]
    out = {"views": np.array(views)}
    for kind in SHOW:
        seed = 310000 + 10 * KINDS.index(kind)
        gt = scene.encode(d.chairs(kind, COUNT, seed, split))
        bench = Bench(scene, gt, 50, views=(1,))
        cases = [c for c in bench.cases if c[0] == rig]
        made = {"truth": gt}
        for name, prior in (("none", None), ("prior", model)):
            made[name] = torch.cat(
                [d.solve(scene, c[6], c[3], c[5], prior, 1.5) for c in cases]
            )
        held = {k: scene.render(x, HELD)[0] for k, x in made.items()}
        err = {k: 1000 * (held[k] - held["truth"]).square().mean(1) for k in ("none", "prior")}
        i = int(err["prior"].argsort()[COUNT // 2])
        print(kind, "chair", i, {k: round(float(v[i]), 2) for k, v in err.items()},
              "means", {k: round(float(v.mean()), 2) for k, v in err.items()})
        out[kind] = np.stack([
            sharp.render(x[i : i + 1], views)[0].reshape(3, SIZE, SIZE).cpu().numpy()
            for x in made.values()
        ])
        out[kind + "_err"] = np.array([float(err["none"][i]), float(err["prior"][i])])
    np.savez_compressed(f"outputs/diverse/gallery{12 * split}.npz", **out)


def draw(split):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["font.sans-serif"] = ["PingFang SC", "Hiragino Sans GB", "Noto Sans CJK SC"]
    show = dict(cmap="gray", vmin=0, vmax=1)
    ink, muted, white = "#191919", "#666666", dict(facecolor="white")

    fig, axes = plt.subplots(2, 11, figsize=(17, 3.9), **white)
    for j, kind in enumerate(KINDS):
        g = d.chairs(kind, 2, 21, split)[1:]
        s = d.Scene(g[0], "cpu", size=SIZE)
        for i, view in enumerate((HELD[0], (180, 0))):
            axes[i, j].imshow(s.render(s.encode(g), [view])[0].reshape(SIZE, SIZE), **show)
            axes[i, j].axis("off")
        role = "" if j == 0 else "（练过）" if kind in d.TRAIN_KINDS else "（只考试）"
        axes[0, j].set_title(f"{NAMES[kind]}\n{role}", fontsize=11, color=ink)
    fig.text(0.01, 0.02, "每列是同一把椅子的两个角度：上排斜看，下排从背后正看。", color=muted, fontsize=10)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(DEST / f"chairs{12 * split}.png", dpi=130)

    data = np.load(f"outputs/diverse/gallery{12 * split}.npz")
    fig, axes = plt.subplots(len(SHOW), 7, figsize=(12.5, 11.6), **white)
    titles = ["输入的照片"] + [f"角度{a}：{n}" for a in "AB" for n in ("真实", "不加先验", "加先验")]
    for i, kind in enumerate(SHOW):
        x, err = data[kind], data[kind + "_err"]
        for j, image in enumerate([x[0, 0]] + [x[m, v] for v in (1, 2) for m in range(3)]):
            axes[i, j].imshow(image, **show)
            axes[i, j].set_xticks([]), axes[i, j].set_yticks([])
            if i == 0:
                axes[i, j].set_title(titles[j], fontsize=12, color=ink)
        role = "" if kind == "plain" else "\n（练过）" if kind in d.TRAIN_KINDS else "\n（没练过）"
        axes[i, 0].set_ylabel(NAMES[kind] + role, rotation=0, ha="right", va="center",
                              fontsize=12, color=ink, labelpad=8)
        for j, e in ((2, err[0]), (3, err[1])):
            axes[i, j].set_xlabel(f"误差 {e:.1f}", fontsize=10, color=muted)
    fig.text(0.01, 0.01, f"{12 * split} 个椭球，只给左边这 1 张照片。每种椅子取“加先验”误差处于中间的那一把，"
             "没有挑好看的。误差是 4 个新角度的平均（×1000）。", color=muted, fontsize=10)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(DEST / f"reconstructions{12 * split}.png", dpi=130)


if __name__ == "__main__":
    {"solve": solve, "draw": draw}[sys.argv[1]](int(sys.argv[2]))
