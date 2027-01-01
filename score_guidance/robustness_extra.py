"""Second batch of chairs, same protocol as robustness.py.

Run: python -m score_guidance.robustness_extra
Rules were fixed in docs/robustness.md before any result of either batch was read.
"""

import csv
from multiprocessing import get_context

import torch

from . import robustness as base
from .scene import BASIS

CONDITIONS = [
    "untied", "corners", "seat_turned",  # same look, generated differently
    "short_leg", "skewed_back", "double_back",  # similar rule, different look
    "seat_turned+start", "double_back+start",
]


def chair(name, count, seed, straight=False):
    rng = torch.Generator().manual_seed(seed)
    u = 2 * torch.rand(count, 7, generator=rng, dtype=torch.float64) - 1
    extra = 2 * torch.rand(count, 2, generator=rng, dtype=torch.float64) - 1
    leg = torch.randint(4, (count,), generator=rng)
    if name == "corners":  # Every proportion sits at an end of its range.
        u = torch.where(u < 0, -1.0, 1.0).double()
    w = 0.39 + 0.095 * u[:, 0]
    # In training, depth follows width. Here it follows an independent width.
    wide = 0.39 + 0.095 * extra[:, 0] if name == "untied" else w
    dep = wide * (0.94 + 0.09 * u[:, 1])
    y = -0.095 + 0.055 * u[:, 2]
    h = 0.60 + 0.115 * u[:, 3]
    tilt = 0.09 + 0.08 * u[:, 4]
    flare = 0.10 + 0.08 * u[:, 5]
    r = 0.046 + 0.009 * u[:, 6]
    parts = []

    def bar(p, q, thick):
        a, b = [
            torch.stack([torch.as_tensor(t).double().expand(count) for t in xyz], -1)
            for xyz in (p, q)
        ]
        length = (b - a).norm(dim=1)
        axis = (b - a) / length[:, None]
        logcov = 2 * (
            thick.log()[:, None, None] * torch.eye(3)
            + (length * 0.37 / thick).log()[:, None, None]
            * axis[:, :, None]
            * axis[:, None, :]
        )
        parts.append(
            torch.cat([(a + b) / 2, torch.einsum("bij,kij->bk", logcov, BASIS)], 1)
        )

    for i, (sx, sz) in enumerate([(1, 1), (-1, 1), (1, -1), (-1, -1)]):
        # A short leg keeps its direction and loses 35% of its length.
        keep = 1 - 0.35 * ((leg == i) & (name == "short_leg"))
        bar(
            (sx * w * 0.81, y, sz * dep * 0.80),
            (
                sx * w * (0.81 + flare * keep),
                y + (-0.76 - y) * keep,
                sz * dep * (0.80 + flare * keep),
            ),
            r,
        )
    if name == "double_back":  # Two wide slats, so that a second back fits.
        for s in (-1, 1):
            bar((-1.13 * w, y, s * dep * 0.48), (1.13 * w, y, s * dep * 0.48), dep * 0.34)
    else:
        for i in range(4):
            if name == "seat_turned":  # Slats run front to back.
                x = (i - 1.5) * w * 0.48
                bar((x, y, -1.13 * dep), (x, y, 1.13 * dep), w * 0.245)
            else:
                z = (i - 1.5) * dep * 0.48
                bar((-1.13 * w, y, z), (1.13 * w, y, z), dep * 0.245)
    # The back leans 0.2 sideways, to a random side.
    side = 0.2 * extra[:, 1].sign() * (name == "skewed_back")
    backs = (-1, 1) if name == "double_back" else (-1,)
    for s in backs:
        for sx in (-1, 1):
            bar(
                (sx * w * 0.81, y, s * dep * 0.8),
                (sx * w * 0.81 + side, y + h, s * (dep * 0.8 + tilt)),
                r,
            )
    for s in backs:
        for f in (0.88,) if name == "double_back" else (0.48, 0.88):
            z = s * (dep * 0.8 + tilt * f)
            bar(
                (-w * 0.87 + side * f, y + h * f, z),
                (w * 0.87 + side * f, y + h * f, z),
                r * 1.44,
            )
    return torch.stack(parts, 1)


def job(task):
    base.chair = chair
    return base.job(task)


def main(workers=8):
    base.DEST.mkdir(parents=True, exist_ok=True)
    tasks = [(c, s) for c in CONDITIONS for s in base.SEEDS]
    with get_context("spawn").Pool(workers) as pool, (
        base.DEST / "extra.csv"
    ).open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(base.FIELDS)
        for task, rows in zip(tasks, pool.imap(job, tasks)):
            out.writerows(rows)
            print(*task, len(rows), flush=True)


if __name__ == "__main__":
    main()
