"""Figures for matched ablations and fixed examples, rendered from saved fits."""

import csv
from statistics import mean

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from .experiment import COUNT, MODES, RIGS, TRAIN, UNSEEN
from .scene import HELD, SIZE, Scene

INK = "#162c41"
MUTED = "#506479"
TEAL = "#007a70"
ORANGE = "#be512d"
RULE = "#d3dfe4"
TITLES = {
    "observed": "Image only",
    "raw": "Direct prior",
    "projected": "Projected",
    "residual_only": "Residual only",
    "residual": "Joint",
}
# A fixed square-root scale makes small errors visible without normalizing each image.
PALETTE = np.array(
    [[10, 18, 34], [48, 43, 109], [160, 55, 123], [242, 109, 65], [255, 231, 128]]
)


def label(draw, x, y, text, size=26, color=INK, anchor="lm"):
    draw.text(
        (x, y), text, font=ImageFont.load_default(size=size), fill=color, anchor=anchor
    )


def heat(error):
    levels = np.sqrt(np.clip(error, 0, 1))
    colors = [np.interp(levels, np.linspace(0, 1, len(c)), c) for c in PALETTE.T]
    return Image.fromarray(np.stack(colors, axis=-1).astype("uint8"))


def legend(im, y):
    d = ImageDraw.Draw(im)
    label(d, 40, y, "Absolute pixel error", 23)
    im.paste(heat(np.tile(np.linspace(0, 1, 501) ** 2, (16, 1))), (286, y - 8))
    for t in (0, 0.01, 0.04, 0.16, 0.36, 0.64, 1):
        label(d, 286 + 500 * t**0.5, y + 25, f"{t:g}", 18, MUTED, "mm")
    label(
        d,
        im.width - 40,
        y,
        "MSE x 1000   /   four held-out views   /   lower is better",
        22,
        MUTED,
        "rm",
    )


def example(states, records, family, n):
    """Return both actual inputs and the first held-out camera at evaluation resolution."""
    scene = Scene(states["mean"])
    truth = states[family][0]
    inputs = scene.render(truth[None], RIGS["original"][:n])[0].reshape(n, SIZE, SIZE)
    x = torch.stack([truth] + [states[family, "original", n, m, 0][0] for m in MODES])
    views = scene.render(x, HELD)[0].reshape(len(x), len(HELD), SIZE, SIZE)
    err = (views[1:] - views[:1]).abs()
    values = err.square().mean((1, 2, 3))
    result = {}
    for i, m in enumerate(MODES):
        ref = records[family, n, m]
        if not np.isclose(values[i].item(), ref, rtol=1e-6, atol=1e-12):
            raise ValueError(f"Saved geometry disagrees with CSV for {family}/{n}/{m}")
        result[m] = (views[i + 1, 0], err[i, 0], 1000 * ref)
    return inputs, views[0, 0], result


def paste(im, t, x, y, err=False):
    tile = (
        heat(t.numpy())
        if err
        else Image.fromarray((255 * t.clamp(0, 1)).byte().numpy())
    )
    im.paste(
        tile.resize(
            (192, 192), Image.Resampling.NEAREST if err else Image.Resampling.BILINEAR
        ),
        (x, y),
    )


def number(v):
    return f"{v:.4f}" if v < 1 else f"{v:.3f}"


def core(examples, path):
    im = Image.new("RGB", (1520, 1020), "white")
    d = ImageDraw.Draw(im)
    label(d, 40, 46, "What does the learned prior add?", 42)
    label(
        d,
        40,
        96,
        "One input view. Same starting geometry, residual solver and 24 updates. Only the prior changes.",
        26,
        MUTED,
    )
    cols = [178, 385, 620, 827, 1062, 1269]
    for j, title in enumerate(
        ["Input", "Reference", "No prior", "Error", "With prior", "Error"]
    ):
        label(d, cols[j] + 96, 158, title, 26, TEAL if j >= 4 else INK, "mm")
    for i, c in enumerate(TRAIN):
        y = 190 + i * 250
        inputs, gt, result = examples[c, 1]
        label(d, 40, y + 96, c.title(), 28)
        paste(im, inputs[0], cols[0], y)
        paste(im, gt, cols[1], y)
        for j, m in [(2, "residual_only"), (4, "residual")]:
            pred, err, v = result[m]
            paste(im, pred, cols[j], y)
            paste(im, err, cols[j + 1], y, True)
            label(
                d,
                cols[j] + 199,
                y + 216,
                "MSE x 1000    " + number(v),
                24,
                TEAL if j == 4 else INK,
                "mm",
            )
        d.line((40, y + 239, 1480, y + 239), RULE, 2)
    legend(im, 964)
    im.save(path)


def gallery(examples, rows, title, subtitle, path):
    im = Image.new("RGB", (1640, 280 + 460 * len(rows)), "white")
    d = ImageDraw.Draw(im)
    label(d, 40, 46, title, 40)
    label(d, 40, 96, subtitle, 25, MUTED)
    cols = [170 + 208 * j for j in range(7)]
    for x, name in zip(cols, ["Input", "Reference", *[TITLES[m] for m in MODES]]):
        label(d, x + 96, 158, name, 24, TEAL if name == "Joint" else INK, "mm")
    for i, (c, n) in enumerate(rows):
        y = 188 + i * 460
        inputs, gt, result = examples[c, n]
        label(d, 30, y + 74, c.title(), 27)
        label(d, 30, y + 112, "1 view" if n == 1 else "2 views", 23, MUTED)
        label(d, cols[1] + 96, y + 302, "Pixel error  >", 23, MUTED, "mm")
        for k, t in enumerate(inputs):
            paste(im, t, cols[0], y + 202 * k)
            label(d, cols[0] + 10, y + 202 * k + 17, f"Input {k + 1}", 18, "white")
        paste(im, gt, cols[1], y)
        for x, m in zip(cols[2:], MODES):
            pred, err, v = result[m]
            paste(im, pred, x, y)
            paste(im, err, x, y + 202, True)
            label(
                d,
                x + 96,
                y + 420,
                number(v),
                27,
                TEAL if m == "residual" else INK,
                "mm",
            )
        d.line((30, y + 447, 1610, y + 447), RULE, 2)
    legend(im, im.height - 55)
    im.save(path)


def ablations(pairs, path):
    im = Image.new("RGB", (1520, 944), "white")
    d = ImageDraw.Draw(im)
    label(d, 40, 46, "Which changes improve novel-view reconstruction?", 40)
    label(
        d,
        40,
        98,
        "One mark per object. Each comparison uses the same inputs and starting geometry.",
        25,
        MUTED,
    )
    for x, color, name in [
        (40, TEAL, "Lower error"),
        (256, ORANGE, "Higher error"),
        (482, RULE, "Tie"),
    ]:
        d.rectangle((x, 141, x + 22, 163), fill=color)
        label(d, x + 34, 152, name, 23)
    label(
        d, 1480, 152, "Mean held-out MSE x 1000   /   lower is better", 25, MUTED, "rm"
    )
    comparisons = [
        ("Learned prior", "residual_only", "residual"),
        ("Soft projection", "raw", "projected"),
        ("Residual update", "projected", "residual"),
    ]
    for j, n in enumerate((1, 2)):
        x = 391 + 554 * j
        label(
            d,
            x + 254,
            218,
            "One input view" if n == 1 else "Two input views",
            30,
            INK,
            "mm",
        )
        for k, c in enumerate(TRAIN):
            label(d, x + 80 + 172 * k, 263, c.title(), 21, MUTED, "mm")
        for i, (name, a, b) in enumerate(comparisons):
            y = 310 + i * 204
            d.line((40, y - 20, 1480, y - 20), RULE, 2)
            if j == 0:
                label(d, 40, y + 43, name, 32)
                label(d, 40, y + 94, TITLES[a] + " to " + TITLES[b], 23, MUTED)
            u, v = pairs[n][a], pairs[n][b]
            wins = sum(bv < av for av, bv in zip(u, v))
            for idx, (av, bv) in enumerate(zip(u, v)):
                left = x + (idx // COUNT) * 172 + (idx % COUNT) * 13
                color = TEAL if bv < av else ORANGE if bv > av else RULE
                d.rounded_rectangle((left, y + 6, left + 10, y + 46), 2, fill=color)
            label(
                d,
                x + 248,
                y + 90,
                f"{number(mean(u) * 1000)}   to   {number(mean(v) * 1000)}",
                31,
                INK,
                "mm",
            )
            label(d, x + 248, y + 138, f"{wins} of {len(u)} improved", 24, TEAL, "mm")
    im.save(path)


@torch.no_grad()
def plot_results(source, pairs):
    torch.set_num_threads(2)
    out = source / "figures"
    out.mkdir(exist_ok=True)
    ablations(pairs, out / "ablations.png")
    for tag in ("", "assisted_"):
        states = torch.load(source / f"{tag}states.pt", weights_only=True)
        with (source / f"{tag}results.csv").open() as f:
            records = {
                (r["family"], int(r["views"]), r["method"]): float(r["held_mse"])
                for r in csv.DictReader(f)
                if r["id"] == "0"
                and r["rig"] == "original"
                and r["seed"] in ("shared", "0")
            }
        examples = {
            (c, n): example(states, records, c, n)
            for c in (UNSEEN if tag else TRAIN + UNSEEN)
            for n in (1, 2)
        }
        if not tag:
            core(examples, out / "prior.png")
            for n in (1, 2):
                gallery(
                    examples,
                    [(c, n) for c in TRAIN],
                    "One input view" if n == 1 else "Two input views",
                    "New objects from training categories. Each error map compares the rendering above it with the reference.",
                    out / f"main_{n}v.png",
                )
        gallery(
            examples,
            [(c, n) for c in UNSEEN for n in (1, 2)],
            "Category-specific templates" if tag else "Unseen categories",
            "Extra information: a mean shape from the target category. The prior stays frozen."
            if tag
            else "Initialization uses only training-category templates. The prior has never seen benches or ladders.",
            out / ("templates.png" if tag else "unseen.png"),
        )
