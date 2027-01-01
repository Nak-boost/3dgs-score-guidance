"""Does a prior trained on more varied chairs help on new kinds of chairs?

Run on a GPU: python -m score_guidance.diverse_study SPLIT SEEDS
The rules were fixed in docs/diverse.md before any result was read.
"""

import csv
import sys
from pathlib import Path
from time import perf_counter

import torch

from . import diverse as d
from .experiment import RIGS
from .scene import HELD
from .solver import train as train_original

DEST = Path("outputs/diverse")
TOTAL, COUNT, STEPS = 20000, 100, 10000
STRENGTHS = (0.2, 0.35, 0.6, 1.0, 1.5, 2.5)
FIELDS = (
    "gaussians prior kinds seed trust strength condition id rig views "
    "held_mse input_mse chamfer surprise"
).split()


class Original(torch.nn.Module):
    """The network and training recipe of the original project, on chairs."""

    def __init__(self, data, seed):
        super().__init__()
        self.net = train_original(data.double().cpu(), seed).to(data.device)

    def forward(self, x, sigma):
        return self.net(torch.cat([x, sigma.log()], 1))


def recipe(kinds):
    return ["plain"] + d.TRAIN_KINDS[:kinds]


def dataset(scene, split, kinds, seed, total):
    names = recipe(kinds)
    return [
        scene.encode(d.chairs(k, total // len(names), seed + 10 * i, split))
        for i, k in enumerate(names)
    ]


def build(name, groups, n, seed, steps):
    torch.manual_seed(seed)
    data = torch.cat(groups)
    if name == "original":
        return Original(data[:768], seed), float("nan")
    if name == "mixture":
        return d.Mixture(groups).to(data.device), float("nan")
    if name == "mlp":
        model = d.MLP(9 * n, 1024, 4)
    elif name == "transformer":
        model = d.Transformer(n)
    elif name == "hybrid":
        model = d.Hybrid(d.Mixture(groups), d.Transformer(n))
    return d.train(model, data, steps, seed=seed)


def errors(scene, pred, gt, views, images, held):
    """Held-out error, input error and centre distance of every chair."""
    a, b = scene.params(pred)[:, :, :3], scene.params(gt)[:, :, :3]
    dist = torch.cdist(a, b)
    return torch.stack(
        [
            (scene.render(pred, HELD)[0] - held).square().mean(1),
            (scene.render(pred, views)[0] - images).square().mean(1),
            0.5 * (dist.amin(1).mean(1) + dist.amin(2).mean(1)),
        ],
        1,
    )


class Bench:
    """Fixed photographs and starts, shared by every method."""

    def __init__(self, scene, gt, chunk, views=(1, 2)):
        self.scene, self.cases = scene, []
        start = torch.zeros_like(gt[:1])  # The mean plain chair.
        for rig, cams in RIGS.items():
            for n in views:
                for at in range(0, len(gt), chunk):
                    part = gt[at : at + chunk]
                    images = scene.render(part, cams[:n])[0]
                    x0 = d.initialize(scene, start, cams[:n], images)
                    held = scene.render(part, HELD)[0]
                    self.cases.append((rig, n, at, cams[:n], part, images, x0, held))

    @torch.no_grad()
    def run(self, prior=None, strength=0.35, limit=None):
        for rig, n, at, cams, gt, images, x0, held in self.cases:
            pred = d.solve(self.scene, x0, cams, images, prior, strength, limit)
            surprise = torch.full((len(gt), 1), float("nan"), device=gt.device)
            if prior is not None:
                eps = prior(x0, torch.full_like(x0[:, :1], d.SIGMAS[0]))
                surprise = eps.square().mean(1, keepdim=True).sqrt()
                if limit is not None:
                    surprise = surprise / limit[0]
            m = errors(self.scene, pred, gt, cams, images, held)
            yield rig, n, at, torch.cat([m, surprise], 1).tolist()


def main(split, seeds, smoke=False):
    torch.backends.cuda.matmul.allow_tf32 = False
    device = "cuda" if torch.cuda.is_available() else "cpu"
    total, count, steps = (700, 4, 30) if smoke else (TOTAL, COUNT, STEPS)
    DEST.mkdir(parents=True, exist_ok=True)
    chunk = {1: 200, 2: 100, 4: 50}[split]
    scene = d.Scene(d.chairs("plain", 4096, 100000, split).mean(0), device)
    conditions = ["plain"] + d.TRAIN_KINDS + d.NEW_KINDS
    gt = torch.cat(
        [
            scene.encode(d.chairs(k, count, 310000 + 10 * i, split))
            for i, k in enumerate(conditions)
        ]
    )
    test = Bench(scene, gt, chunk)
    plan = [("mixture", 0), ("transformer", 0), ("mixture", 6)]
    plan += [("transformer", 6), ("hybrid", 6)]
    if split == 1:
        plan += [("original", 0), ("transformer", 2), ("transformer", 4), ("mlp", 6)]
    name = f"{'smoke_' if smoke else ''}n{12 * split}.csv"
    began = perf_counter()
    with (DEST / name).open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(FIELDS)

        def record(label, kinds, seed, trust, strength, **options):
            for rig, n, at, rows in test.run(strength=strength, **options):
                for i, row in enumerate(rows):
                    j = at + i
                    out.writerow(
                        [12 * split, label, kinds, seed, trust, strength]
                        + [conditions[j // count], j % count, rig, n, *row]
                    )
            f.flush()

        record("none", 0, 0, 0, 0.0)
        for prior_name, kinds in plan:
            groups = dataset(scene, split, kinds, 110000, total)
            own = torch.cat(dataset(scene, split, kinds, 210000, 20 if smoke else 105))
            fresh = torch.cat(dataset(scene, split, kinds, 410000, 2100))
            tune = Bench(scene, own, chunk, views=(1,))
            for seed in range(1 if prior_name == "mixture" else seeds):
                model, loss = build(prior_name, groups, 12 * split, seed, steps)
                score = {
                    s: sum(r[0] for *_, rows in tune.run(model, s) for r in rows)
                    for s in STRENGTHS
                }
                best = min(score, key=score.get)
                limit = d.calibrate(model, fresh)
                record(prior_name, kinds, seed, 0, best, prior=model)
                record(prior_name, kinds, seed, 1, best, prior=model, limit=limit)
                print(
                    f"N={12 * split} {prior_name} kinds={kinds} seed={seed} "
                    f"loss={loss:.4f} strength={best} {perf_counter() - began:.0f}s",
                    flush=True,
                )
    print("STUDY_DONE", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]), "smoke" in sys.argv)
