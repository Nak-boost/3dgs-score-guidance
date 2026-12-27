"""Controlled 2x2 experiment. Run from the folder populated by paired_train.py."""

import argparse
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean

import torch
import compact
from bike import cholesky_step
from complex_run import load, save_csv
from complex_shapes import SHAPES
from paired_train import BUDGETS, EPOCHS, SEEDS, TEST, TRAIN, VALID
from score_guidance import scene, solver
from score_guidance.scene import BASIS, SEEN, HELD, Scene

SIZE, EVAL, COUNT = 48, 96, 6
LAM, STRENGTH = 10.0, 0.18
STEPS = (6, 12, 24)
RATES = (0.01, 0.03, 0.08)
METHODS = ("adam", "adam_prior", "gn", "joint")
RETEST = 173021
RETEST_METHODS = ("adam", "adam_gauss", "projected", "gn", "gaussian")
# Matched detail, fixed target 96 and fixed budget 48. Shared cells run once.
CELLS = ((12, 12), (48, 48), (96, 96), (96, 12), (96, 48), (12, 48))


def dimensions(n):
    scene.N = compact.N = n
    scene.D = compact.D = solver.D = n * 9


def render(g, views, size):
    """Expand the projected quadratic on a shared pixel basis for fast scoring."""
    grid = Scene(g[0], size).grid
    x, y = grid.mT
    basis = torch.stack([x * x, x * y, y * y, x, y, torch.ones_like(x)])
    s, Q = torch.linalg.eigh(torch.einsum("bnk,kij->bnij", g[..., 3:], BASIS))
    C = (Q * s.exp().unsqueeze(-2)) @ Q.mT
    result = []
    for cam in views:
        P = scene.camera(*cam)
        A = torch.linalg.inv(P @ C @ P.T)
        mu = g[..., :3] @ P.T
        u = (A @ mu.unsqueeze(-1)).squeeze(-1)
        coeff = torch.stack(
            [
                A[..., 0, 0],
                2 * A[..., 0, 1],
                A[..., 1, 1],
                -2 * u[..., 0],
                -2 * u[..., 1],
                (mu * u).sum(-1),
            ],
            -1,
        )
        alpha = (coeff @ basis).mul_(-0.5).exp_().mul_(0.94)
        result.append(1 - (1 - alpha).prod(1))
    return torch.stack(result, 1)


@torch.no_grad()
def solve(sc, views, obs, method, lr, model=None, steps=STEPS):
    x = sc.mean.new_zeros(len(obs), sc.mean.numel())
    first, second = torch.zeros_like(x), torch.zeros_like(x)
    scale = (32 / SIZE) ** 2
    adam = method.startswith("adam") or method == "projected"
    elapsed = 0.0
    for k in range(1, max(steps) + 1):
        start = time.perf_counter()
        H, grad = compact.compact(
            sc, x, views, obs.flatten(1), gradient_only=adam and method != "projected"
        )
        grad.mul_(scale)
        d = 0.0
        if model is not None:
            sigma = 0.38 * (0.07 / 0.38) ** ((k - 1) / (STEPS[-1] - 1))
            inp = torch.cat([x, x.new_full((len(x), 1), math.log(sigma))], 1)
            d = -STRENGTH * sigma * model(inp.float()).double()
        if adam:
            if method == "projected":
                d = cholesky_step(H.mul_(scale), d, LAM)
            first.mul_(0.9).add_(grad, alpha=0.1)
            second.mul_(0.999).addcmul_(grad, grad, value=0.001)
            denom = (second / (1 - 0.999**k)).sqrt_().add_(1e-8)
            x = x - lr * (first / (1 - 0.9**k)) / denom + d
        else:
            x = x + cholesky_step(H.mul_(scale), d - LAM * grad, LAM)
        elapsed += time.perf_counter() - start
        if k in steps:
            assert torch.isfinite(x).all()
            yield k, sc.params(x), elapsed


def directory(cat, n):
    return Path("data") / cat / str(n)


def validate(cat):
    torch.set_num_threads(2)
    dimensions(48)
    sc = Scene(load(directory(cat, 48) / "mean.pt"), SIZE)
    gt = SHAPES[cat](48, 3, VALID)
    images, ref = render(gt, SEEN, SIZE), render(gt, HELD, EVAL)
    rows = []
    for v in (1, 2):
        for lr in RATES:
            _, pred, _ = next(
                solve(sc, SEEN[:v], images[:, :v], "adam", lr, steps=(24,))
            )
            err = (render(pred, HELD, EVAL) - ref).square().mean() * 1000
            rows.append(dict(category=cat, views=v, lr=lr, val_mse=float(err)))
    return rows


def conditions(t, n):
    for m in METHODS:
        if m in ("adam", "gn"):
            yield m, -1, 0
        else:
            for e in EPOCHS if t == n == 48 else [EPOCHS[-1]]:
                for s in SEEDS:
                    yield m, s, e


class GaussianScore:
    """E[eps | x+sigma eps] under a centered Gaussian fitted to training shapes."""

    def __init__(self, data):
        values, self.vectors = torch.linalg.eigh(data.T @ data / len(data))
        self.values = values.clamp_min(0.0)

    def __call__(self, inp):
        sigma = inp[:, -1:].double().exp()
        coeff = inp[:, :-1].double() @ self.vectors
        return (coeff * sigma / (self.values + sigma.square())) @ self.vectors.T


def run(job, analytic=False, retest=False):
    cat, t, n, v, lr = job
    torch.set_num_threads(2)
    start = time.perf_counter()
    dimensions(n)
    folder = directory(cat, n)
    sc = Scene(load(folder / "mean.pt"), SIZE)
    gt = SHAPES[cat](t, COUNT, RETEST if retest else TEST)
    views = SEEN[:v]
    images, ref = render(gt, views, SIZE), render(gt, HELD, EVAL)
    rows, states = [], {}
    cases = [("gaussian", -1, 0)] if analytic else conditions(t, n)
    if retest:
        cases = [(m, -1, 0) for m in RETEST_METHODS]
    for method, seed, epoch in cases:
        model = None
        if method in ("gaussian", "adam_gauss", "projected"):
            model = GaussianScore(sc.encode(SHAPES[cat](n, 512, TRAIN)))
        if epoch:
            model = solver.network()
            model.load_state_dict(load(folder / f"s{seed}_e{epoch}.pt"))
            model.eval()
        steps = STEPS + (96,) if method == "adam" and not retest else STEPS
        for k, pred, sec in solve(sc, views, images, method, lr, model, steps):
            states[(method, seed, epoch, k)] = pred
            fit = (render(pred, views, SIZE) - images).square().mean((1, 2)) * 1000
            err = (render(pred, HELD, EVAL) - ref).square().mean(2) * 1000
            assert torch.isfinite(err).all() and torch.isfinite(fit).all()
            if t == n:
                dist = (pred[..., :3] - gt[..., :3]).norm(dim=-1).mean(1)
            for i in range(COUNT):
                mse = float(err[i].mean())
                rows.append(
                    dict(
                        category=cat,
                        target=t,
                        n=n,
                        views=v,
                        method=method,
                        seed=seed,
                        epoch=epoch,
                        step=k,
                        sample=i + 1,
                        mse=mse,
                        psnr=10 * math.log10(1000 / mse),
                        fit=float(fit[i]),
                        center=float(dist[i]) if t == n else "",
                        batch_s=sec,
                        **{f"cam{j + 1}": a for j, a in enumerate(err[i].tolist())},
                    )
                )
    name = (
        Path("retest" if retest else "analytic" if analytic else "runs")
        / f"{cat}_{t}_{n}_{v}"
    )
    torch.save(states, name.with_suffix(".pt"))
    save_csv(name.with_suffix(".csv"), rows)
    print(name, len(rows), round(time.perf_counter() - start, 2), flush=True)


def analytic_job(job):
    run(job, True)


def retest_job(job):
    run(job, retest=True)


def main(workers, analytic=False, retest=False):
    if retest:
        Path("retest").mkdir(exist_ok=True)
        lr = json.loads(Path("config.json").read_text())["lr"]
        jobs = [(cat, n, n, v, lr) for n in (48, 96) for v in (1, 2) for cat in SHAPES]
        with ProcessPoolExecutor(workers) as pool:
            list(pool.map(retest_job, jobs))
        return
    if analytic:
        Path("analytic").mkdir(exist_ok=True)
        jobs = [(cat, n, n, v, None) for n in BUDGETS for v in (1, 2) for cat in SHAPES]
        with ProcessPoolExecutor(workers) as pool:
            list(pool.map(analytic_job, jobs))
        return
    Path("runs").mkdir(exist_ok=True)
    with ProcessPoolExecutor(workers) as pool:
        rows = sum(pool.map(validate, SHAPES), [])
        save_csv(Path("validation.csv"), rows)
        scores = {a: mean(r["val_mse"] for r in rows if r["lr"] == a) for a in RATES}
        lr = min(scores, key=scores.get)
        print("Validation", scores, "selected", lr, flush=True)
        cfg = dict(
            train=TRAIN,
            validation=VALID,
            test=TEST,
            count=COUNT,
            seeds=SEEDS,
            epochs=EPOCHS,
            budgets=BUDGETS,
            target_budget=CELLS,
            input_size=SIZE,
            held_size=EVAL,
            input_cameras=SEEN,
            held_cameras=HELD,
            methods=METHODS,
            steps=STEPS,
            adam_extra=96,
            lr=lr,
            lam=LAM,
            strength=STRENGTH,
            workers=workers,
            torch=str(torch.__version__),
        )
        Path("config.json").write_text(json.dumps(cfg, indent=2))
        jobs = [(cat, t, n, v, lr) for t, n in CELLS for v in (1, 2) for cat in SHAPES]
        list(pool.map(run, jobs))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--analytic", action="store_true")
    parser.add_argument("--retest", action="store_true")
    args = parser.parse_args()
    main(args.workers, args.analytic, args.retest)
