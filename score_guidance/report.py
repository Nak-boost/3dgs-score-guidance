"""Per-object statistics and a fixed selection of held-out renderings."""

import csv
import math
from statistics import mean

import torch
from PIL import Image, ImageDraw, ImageFont

from .experiment import COUNT, DEST, MODES, RIGS, TRAIN, UNSEEN
from .scene import HELD, Scene


def summarize(source=DEST, output=DEST):
    metrics = ("input_mse", "held_mse", "chamfer")
    methods = ["start", *MODES]
    with (output / "summary.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(
            [
                "protocol",
                "family",
                "views",
                "metric",
                *methods,
                "wins_over_raw",
                "wins_over_projected",
                "wins_over_residual_only",
                "count",
            ]
        )
        for tag, families in [("", TRAIN + UNSEEN), ("assisted_", UNSEEN)]:
            with (source / f"{tag}results.csv").open() as f:
                rows = list(csv.DictReader(f))
            keyed = {
                (r["family"], r["views"], r["id"], r["rig"], r["method"], r["seed"]): r
                for r in rows
            }
            assert len(keyed) == len(rows) == len(families) * 2 * COUNT * len(RIGS) * 9
            for n in ("1", "2"):
                by_type = [(c, [c]) for c in families]
                if not tag:
                    by_type.append(("seen", TRAIN))
                for family, group in by_type:
                    for metric in metrics:
                        data = {}
                        for m in methods:
                            seeds = (
                                ["shared"]
                                if m in ("start", "observed", "residual_only")
                                else ["0", "1"]
                            )
                            data[m] = [
                                mean(
                                    float(keyed[c, n, str(i), rig, m, s][metric])
                                    for rig in RIGS
                                    for s in seeds
                                )
                                for c in group
                                for i in range(COUNT)
                            ]
                        wins = [
                            sum(a < b for a, b in zip(data["residual"], data[m]))
                            for m in ["raw", "projected", "residual_only"]
                        ]
                        vals = [mean(data[m]) for m in methods]
                        assert all(math.isfinite(v) for v in vals)
                        writer.writerow(
                            [
                                tag.rstrip("_") or "main",
                                family,
                                n,
                                metric,
                                *vals,
                                *wins,
                                len(group) * COUNT,
                            ]
                        )
                        if metric == "held_mse":
                            print(
                                tag,
                                family,
                                n,
                                metric,
                                *[round(v * 1000, 4) for v in vals],
                                wins,
                            )


def figure():
    torch.set_num_threads(2)
    s = torch.load(DEST / "states.pt", weights_only=True)
    extra = torch.load(DEST / "assisted_states.pt", weights_only=True)
    side = 140
    scene = Scene(s["mean"], side)
    torch.testing.assert_close(s["mean"], extra["mean"])
    canvas = Image.new("RGB", (1152, 1140), "white")
    draw = ImageDraw.Draw(canvas)

    def label(x, y, text, size=16):
        draw.text((x, y), text, fill="#193146", font=ImageFont.load_default(size=size))

    label(18, 10, "Two input views   /   reconstruction from a held-out camera", 24)
    label(
        18,
        47,
        "First instance of each family, first camera pair, seed 0. Only the last two rows get a target-family template.",
    )
    for j, title in enumerate(
        [
            "Reference",
            "Warm start",
            "Observed",
            "Raw prior",
            "Projected",
            "Residual only",
            "Residual + prior",
        ]
    ):
        label(136 + 144 * j, 82, title)
    for i, c in enumerate(TRAIN + UNSEEN + UNSEEN):
        states = s if i < 5 else extra
        torch.testing.assert_close(states[c], s[c])
        y = 108 + 146 * i
        label(14, y + 43, c.capitalize(), 19)
        label(
            14,
            y + 73,
            "Assisted" if i >= 5 else ("Held out" if c in UNSEEN else "Seen"),
        )
        x = torch.stack(
            [states[c][0]]
            + [states[c, "original", 2, m, 0][0] for m in ["start", *MODES]]
        )
        for j, tile in enumerate(scene.render(x, HELD[:1])[0].reshape(-1, side, side)):
            canvas.paste(
                Image.fromarray((tile.clamp(0, 1) * 255).byte().numpy()),
                (136 + 144 * j, y),
            )
    canvas.save(DEST / "comparison.png")


if __name__ == "__main__":
    summarize()
    figure()
