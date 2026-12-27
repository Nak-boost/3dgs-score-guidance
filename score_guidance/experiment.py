"""Small multi-family study with a shared, unlabeled prior and frozen test protocol."""

import csv
from pathlib import Path
from time import perf_counter

import torch

from .families import TRAIN, UNSEEN, objects
from .scene import HELD, SEEN, D, Scene
from .solver import linearize, solve, train

DEST = Path("outputs")
RIGS = {"original": SEEN, "opposite": [(-26, 13), (8, 12)]}
COUNT = 12
MODES = ["observed", "raw", "projected", "residual_only", "residual"]


def initialize(scene, templates, views, images):
    refs = scene.render(templates, views)[0]
    choice = torch.cdist(images, refs).argmin(1)
    x = templates[choice].clone()
    for _ in range(8):
        H, g = linearize(scene, x, views, images)
        x -= torch.linalg.solve(H + 0.08 * torch.eye(D), g.unsqueeze(-1)).squeeze(-1)
    return x, choice


def measure(scene, x, views, images, gt, held_images):
    def mse(cams, y):
        return (scene.render(x, cams)[0] - y).square().mean(1)

    # Symmetric nearest-centre distance without assuming shared part identities.
    dist = torch.cdist(scene.params(x)[:, :, :3], scene.params(gt)[:, :, :3])
    cd = 0.5 * (dist.amin(1).mean(1) + dist.amin(2).mean(1))
    return torch.stack([mse(views, images), mse(HELD, held_images), cd], 1)


@torch.no_grad()
def run(
    scene, templates, models, assisted=False, family_filter=None, lam=100.0, rigs=None
):
    states = {"mean": scene.mean, "templates": templates}
    tag = "assisted_" if assisted else ""
    with (DEST / f"{tag}results.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "family",
                "id",
                "rig",
                "views",
                "start",
                "method",
                "seed",
                "input_mse",
                "held_mse",
                "chamfer",
            ]
        )
        for index, family in enumerate(TRAIN + UNSEEN):
            if family_filter and family != family_filter:
                continue
            if assisted and family in TRAIN:
                continue
            # Privileged diagnostic only. No change to network or normalization.
            pool = templates
            if assisted:
                pool = scene.encode(
                    objects(family, 64, 83000 + index).mean(0, keepdim=True)
                )
                states[family, "prototype"] = pool
            gt = scene.encode(objects(family, COUNT, 31220 + index))
            states[family] = gt
            held_images = scene.render(gt, HELD)[0]
            for rig, cams in (rigs or RIGS).items():
                assert set(cams).isdisjoint(HELD)
                for n in (1, 2):
                    views = cams[:n]
                    images = scene.render(gt, views)[0]
                    init, choices = initialize(scene, pool, views, images)
                    results = {}
                    for mode in ["start", *MODES]:
                        shared = mode in ("start", "observed", "residual_only")
                        runs = []
                        for seed, model in enumerate(models[:1] if shared else models):
                            pred = (
                                init
                                if mode == "start"
                                else solve(
                                    scene, init, views, images, model, mode, lam=lam
                                )
                            )
                            states[family, rig, n, mode, seed] = pred
                            metrics = measure(
                                scene, pred, views, images, gt, held_images
                            )
                            assert torch.isfinite(metrics).all()
                            runs.append(metrics)
                            for pair, row in enumerate(metrics.tolist()):
                                writer.writerow(
                                    [
                                        family,
                                        pair,
                                        rig,
                                        n,
                                        family if assisted else TRAIN[choices[pair]],
                                        mode,
                                        "shared" if shared else seed,
                                        *row,
                                    ]
                                )
                        results[mode] = round(
                            1000 * torch.stack(runs)[:, :, 1].mean().item(), 4
                        )
                    print(family, rig, n, results, flush=True)
                    f.flush()
            torch.save(states, DEST / f"{tag}states.pt")


def main():
    start = perf_counter()
    torch.set_num_threads(2)
    DEST.mkdir(parents=True, exist_ok=True)
    assert set(TRAIN).isdisjoint(UNSEEN)
    sources = torch.stack(
        [objects(name, 256, 1500 + j) for j, name in enumerate(TRAIN)]
    )
    scene = Scene(sources.mean((0, 1)))
    data = scene.encode(sources.flatten(0, 1))
    templates = scene.encode(sources.mean(1))
    models = []
    for seed in (0, 1):
        path = DEST / f"model_{seed}.pt"
        model = train(data, seed)
        torch.save(model.state_dict(), path)
        models.append(model)
    print("Training seconds", round(perf_counter() - start, 1))
    run(scene, templates, models)
    run(scene, templates, models, assisted=True)
    print("Total seconds", round(perf_counter() - start, 1))
