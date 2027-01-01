"""Frozen test of slot alignment and calibrated trust. Run: python -m score_guidance.trust_study

Settings were chosen on separate validation objects and leave-one-class-out
folds of the training families. The test objects below are those of the
original experiment and were not used for any choice.
"""

import csv
import math
from functools import partial
from multiprocessing import get_context
from pathlib import Path
from statistics import mean

import torch

from .experiment import COUNT, RIGS, initialize, measure
from .families import TRAIN, UNSEEN, objects
from .scene import HELD, Scene
from .solver import STRENGTH, train
from .trust import (
    GaussianPrior, NetworkPrior, align_slots, calibrate, shuffle_slots, solve,
)

DEST = Path("outputs/trust")
SEEDS = range(5)
TUNED, POWER = 0.35, 4
# name: (prior, how it enters, strength, align, trust)
METHODS = {
    "none": (None, "none", 0, False, False),
    "raw": ("net", "raw", TUNED, False, False),
    "per_gaussian": ("net", "gaussian", 5.0, False, False),
    "joint_original": ("net", "projected", STRENGTH, False, False),
    "joint_weak": ("net", "projected", 0.05, False, False),
    "joint": ("net", "projected", TUNED, False, False),
    "align": ("net", "projected", TUNED, True, False),
    "trust": ("net", "projected", TUNED, False, True),
    "align_trust": ("net", "projected", TUNED, True, True),
    "mixture": ("mix", "projected", TUNED, False, False),
    "mixture_align_trust": ("mix", "projected", TUNED, True, True),
}
GROUPS = ["familiar", "familiar_shuffled"] + [
    f"{c}_{start}" for c in UNSEEN for start in ("good", "poor")
]
FIELDS = "group family id rig views method seed input_mse held_mse chamfer surprise"


def shared(method):
    return METHODS[method][0] != "net"


def setup():
    src = [objects(c, 256, 1500 + j) for j, c in enumerate(TRAIN)]
    scene = Scene(torch.stack(src).mean((0, 1)))
    data = [scene.encode(s) for s in src]
    fresh = [scene.encode(objects(c, 60, 61000 + j)) for j, c in enumerate(TRAIN)]
    return scene, data, torch.cat(fresh)


def safe(run, x0, images):
    """Solve a batch, isolating objects on which the update diverges."""
    try:
        return run(x0, images)
    except (torch.linalg.LinAlgError, AssertionError):
        if len(x0) == 1:
            return torch.full_like(x0, math.nan)
        return torch.cat(
            [safe(run, a[None], b[None]) for a, b in zip(x0, images)]
        )


def job(task):
    group, seed = task
    torch.set_num_threads(1)
    scene, data, fresh = setup()
    templates = torch.stack([d.mean(0) for d in data])
    net = NetworkPrior(train(torch.cat(data), seed))
    priors = {"net": net, "mix": GaussianPrior(data), None: None}
    limits = {k: calibrate(p, fresh) for k, p in priors.items() if p}
    if group.startswith("familiar"):
        names, pool = TRAIN, templates
    else:
        name, start = group.split("_")
        names, pool = (name,), templates
        if start == "good":
            index = (TRAIN + UNSEEN).index(name)
            pool = scene.encode(objects(name, 64, 83000 + index).mean(0, True))
    gt = torch.cat(
        [
            scene.encode(objects(c, COUNT, 31220 + (TRAIN + UNSEEN).index(c)))
            for c in names
        ]
    )
    held, rows = scene.render(gt, HELD)[0], []
    for rig, cams in RIGS.items():
        for n in (1, 2):
            views = cams[:n]
            images = scene.render(gt, views)[0]
            start, _ = initialize(scene, pool, views, images)
            if group.endswith("shuffled"):
                start = shuffle_slots(scene, start, 3)
            aligned = align_slots(scene, start, templates)
            for method, (kind, mode, strength, align, trust) in METHODS.items():
                if shared(method) and seed:
                    continue
                x0 = aligned if align else start
                options = dict(prior=priors[kind], mode=mode, strength=strength)
                if trust:
                    options.update(limit=limits[kind], power=POWER)
                pred = safe(
                    lambda x, im: solve(scene, x, views, im, **options), x0, images
                )
                ok = pred.isfinite().all(1)
                m = torch.full((len(pred), 3), math.nan, dtype=torch.float64)
                if ok.any():
                    m[ok] = measure(
                        scene, pred[ok], views, images[ok], gt[ok], held[ok]
                    )
                ratio = [math.nan] * len(gt)
                if kind:
                    with torch.no_grad():
                        eps = priors[kind](x0, 0.38)
                    ratio = (eps.square().mean(1).sqrt() / limits[kind][0]).tolist()
                for i, row in enumerate(m.tolist()):
                    rows.append(
                        [group, names[i // COUNT], i % COUNT, rig, n, method]
                        + ["shared" if shared(method) else seed, *row, ratio[i]]
                    )
    return rows


def per_object(rows, group, views, method, metric):
    """Average camera rigs and seeds first, so objects are the unit."""
    cells = {}
    for r in rows:
        if (r["group"], int(r["views"]), r["method"]) == (group, views, method):
            cells.setdefault((r["family"], int(r["id"])), []).append(float(r[metric]))
    return [mean(v) for _, v in sorted(cells.items())]


def load(path):
    with Path(path).open() as f:
        return list(csv.DictReader(f))


def summarize(rows, path):
    with Path(path).open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(
            "group views method held_mse input_mse chamfer diverged "
            "wins_vs_none wins_vs_joint count".split()
        )
        for group in GROUPS:
            for n in (1, 2):
                get = partial(per_object, rows, group, n)
                none, joint = get("none", "held_mse"), get("joint", "held_mse")
                for method in METHODS:
                    err = get(method, "held_mse")
                    good = [e for e in err if math.isfinite(e)]
                    avg = [mean(get(method, k)) for k in ("input_mse", "chamfer")]
                    out.writerow(
                        [group, n, method, mean(err), *avg, len(err) - len(good)]
                        + [sum(a < b for a, b in zip(err, ref)) for ref in (none, joint)]
                        + [len(err)]
                    )


def main(workers=6):
    DEST.mkdir(parents=True, exist_ok=True)
    tasks = [(g, s) for g in GROUPS for s in SEEDS]
    with get_context("spawn").Pool(workers) as pool, (DEST / "results.csv").open(
        "w", newline=""
    ) as f:
        out = csv.writer(f)
        out.writerow(FIELDS.split())
        # Ordered output keeps the file identical between runs.
        for (group, seed), rows in zip(tasks, pool.imap(job, tasks)):
            out.writerows(rows)
            print(group, seed, len(rows), flush=True)
    summarize(load(DEST / "results.csv"), DEST / "summary.csv")


if __name__ == "__main__":
    main()
