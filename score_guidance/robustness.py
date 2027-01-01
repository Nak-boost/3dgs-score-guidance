"""How far from its training chairs does the generative prior stay useful?

Run: python -m score_guidance.robustness
The chairs, methods and success rules were fixed in docs/robustness.md before
the study was run. Nothing here is tuned on its outcome.
"""

import csv
import math
from multiprocessing import get_context
from pathlib import Path

import torch

from .experiment import RIGS, initialize, measure
from .families import TRAIN, objects
from .scene import BASIS, HELD, camera
from .solver import train
from .trust import GaussianPrior, NetworkPrior, align_slots, calibrate, solve
from .trust_study import POWER, TUNED, safe, setup

DEST = Path("outputs/robustness")
COUNT, SEEDS = 100, range(3)
REPAIR, HARM = 0.5, 1.1
SIZES = {"size_1.5": 1.5, "size_2": 2.0, "size_3": 3.0}
CROOKED = {"crooked_0.10": 0.10, "crooked_0.20": 0.20, "crooked_0.35": 0.35}
STRUCTURES = ("slats", "armrest", "three_leg", "stool")
CONDITIONS = (
    ["familiar", *SIZES, *CROOKED, *STRUCTURES] + [f"{s}+start" for s in STRUCTURES]
)
# name: (prior, align and trust)
METHODS = {
    "none": (None, False),
    "net": ("net", False),
    "net_trust": ("net", True),
    "mix": ("mix", False),
    "mix_trust": ("mix", True),
}


def chair(name, count, seed, straight=False):
    """Chairs of the original generator, changed along one axis at a time.

    Size: the seven random proportions reach exactly k times the training range.
    Crooked: one foot moves sideways. Structure: the 12 parts are rearranged.
    `straight` returns the same crooked chairs before the foot is moved.
    """
    rng = torch.Generator().manual_seed(seed)
    u = 2 * torch.rand(count, 7, generator=rng, dtype=torch.float64) - 1
    if name in SIZES:
        u = u / u.abs().amax(1, keepdim=True) * SIZES[name]
    leg = torch.randint(4, (count,), generator=rng)
    angle = 2 * math.pi * torch.rand(count, generator=rng, dtype=torch.float64)
    shift = 0.0 if straight else CROOKED.get(name, 0.0)
    w = 0.39 + 0.095 * u[:, 0]
    dep = w * (0.94 + 0.09 * u[:, 1])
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

    legs = [(1, 1), (-1, 1), (1, -1), (-1, -1)]
    if name == "three_leg":
        legs = [(1, 1), (-1, 1), (0, -1)]
    for i, (sx, sz) in enumerate(legs):
        move = shift * (leg == i)
        bar(
            (sx * w * 0.81, y, sz * dep * 0.80),
            (
                sx * w * (0.81 + flare) + move * angle.cos(),
                -0.76,
                sz * dep * (0.80 + flare) + move * angle.sin(),
            ),
            r,
        )
    low = (y - 0.76) / 2
    if name == "three_leg":  # The spare part braces the two front legs.
        bar((-w * 0.85, low, dep * 0.85), (w * 0.85, low, dep * 0.85), r)
    for i in range(4):
        z = (i - 1.5) * dep * 0.48
        bar((-1.13 * w, y, z), (1.13 * w, y, z), dep * 0.245)
    if name == "stool":  # No back. Four braces join the legs.
        for sx in (-1, 1):
            bar((sx * w * 0.85, low, -dep * 0.85), (sx * w * 0.85, low, dep * 0.85), r)
        for sz in (-1, 1):
            bar((-w * 0.85, low, sz * dep * 0.85), (w * 0.85, low, sz * dep * 0.85), r)
        return torch.stack(parts, 1)
    for sx in (-1, 1):
        bar(
            (sx * w * 0.81, y, -dep * 0.8), (sx * w * 0.81, y + h, -dep * 0.8 - tilt), r
        )
    if name == "armrest":  # Two arms replace the crossbars.
        for sx in (-1, 1):
            arm = y + 0.42 * h
            back = -dep * 0.8 - 0.42 * tilt
            bar((sx * w * 0.9, arm, back), (sx * w * 0.9, arm, dep * 0.7), r * 1.44)
    elif name == "slats":  # Vertical instead of horizontal back slats.
        for sx in (-1, 1):
            bar(
                (sx * w * 0.27, y, -dep * 0.8),
                (sx * w * 0.27, y + h, -dep * 0.8 - tilt),
                r * 1.44,
            )
    else:
        for f in (0.48, 0.88):
            z = -dep * 0.8 - tilt * f
            bar((-w * 0.87, y + h * f, z), (w * 0.87, y + h * f, z), r * 1.44)
    return torch.stack(parts, 1)


def leg_terms(scene, pred, truth, straight, view):
    """Projections telling how much of the bent leg's shift was recovered.

    Returns, for the image plane and for depth, <recovered, true> and <true, true>.
    """
    p, t, s = [scene.params(a)[:, :4, :3] for a in (pred, truth, straight)]
    i = (t - s).norm(dim=2).argmax(1)
    row = torch.arange(len(t))
    rec, true = (p - s)[row, i], (t - s)[row, i]
    axes = camera(*view)
    depth = torch.linalg.cross(axes[0], axes[1])
    a, b = rec @ axes.T, true @ axes.T
    c, d = rec @ depth, true @ depth
    return torch.stack([(a * b).sum(1), (b * b).sum(1), c * d, d * d], 1)


def job(task, count=COUNT, offset=0):
    condition, seed = task
    torch.set_num_threads(1)
    scene, data, fresh = setup()
    templates = torch.stack([d.mean(0) for d in data])
    net = NetworkPrior(train(torch.cat(data), seed))
    priors = {"net": net, "mix": GaussianPrior(data), None: None}
    limits = {k: calibrate(p, fresh) for k, p in priors.items() if p}
    name, _, good = condition.partition("+")
    pool = templates
    if good:  # Oracle start: the average of other chairs of this structure.
        pool = scene.encode(chair(name, 64, 97000 + offset).mean(0, True))
    # Familiar and crooked chairs share proportions, so they can be compared.
    key = 95000 + offset + (0 if name == "familiar" or name in CROOKED else 1)
    gt = scene.encode(chair(name, count, key))
    plain = scene.encode(chair(name, count, key, straight=True))
    held, rows = scene.render(gt, HELD)[0], []
    for rig, cams in RIGS.items():
        for n in (1, 2):
            views = cams[:n]
            images = scene.render(gt, views)[0]
            start, _ = initialize(scene, pool, views, images)
            aligned = align_slots(scene, start, templates)
            for method, (kind, guard) in METHODS.items():
                if kind != "net" and seed:
                    continue
                options = dict(
                    prior=priors[kind], mode="projected" if kind else "none",
                    strength=TUNED,
                )
                if guard:
                    options.update(limit=limits[kind], power=POWER)
                x0 = aligned if guard else start
                pred = safe(
                    lambda x, im: solve(scene, x, views, im, **options), x0, images
                )
                bad = ~pred.isfinite().all(1)
                m = measure(
                    scene, pred.nan_to_num(0), views, images, gt, held
                )
                leg = torch.full((count, 4), math.nan, dtype=torch.float64)
                if name in CROOKED:
                    leg = leg_terms(scene, pred.nan_to_num(0), gt, plain, cams[0])
                m[bad], leg[bad] = math.nan, math.nan
                ratio = [math.nan] * count
                if kind:
                    with torch.no_grad():
                        eps = priors[kind](x0, 0.38)
                    ratio = (eps.square().mean(1).sqrt() / limits[kind][0]).tolist()
                for i in range(count):
                    rows.append(
                        [condition, i, rig, n, method, seed if kind == "net" else "shared"]
                        + m[i].tolist() + [ratio[i]] + leg[i].tolist()
                    )
    return rows


FIELDS = (
    "condition id rig views method seed input_mse held_mse chamfer surprise "
    "image_dot image_norm depth_dot depth_norm"
).split()


def main(workers=8):
    DEST.mkdir(parents=True, exist_ok=True)
    tasks = [(c, s) for c in CONDITIONS for s in SEEDS]
    with get_context("spawn").Pool(workers) as pool, (DEST / "results.csv").open(
        "w", newline=""
    ) as f:
        out = csv.writer(f)
        out.writerow(FIELDS)
        for task, rows in zip(tasks, pool.imap(job, tasks)):
            out.writerows(rows)
            print(*task, len(rows), flush=True)


assert TRAIN[0] == "chair" and callable(objects)


if __name__ == "__main__":
    main()
