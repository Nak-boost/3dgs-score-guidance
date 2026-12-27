"""Additional paired reconstructions for the condition-by-condition picture atlas."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from complex_run import load, save_csv
from paired_run import (
    COUNT,
    EVAL,
    HELD,
    SEEN,
    SIZE,
    TEST,
    SHAPES,
    SEEDS,
    STEPS,
    directory,
    dimensions,
    render,
    Scene,
    solve,
    solver,
)

EXTRA = Path("extra_runs")
NOISE = (3, 8)


def job(args):
    cat, n, v, pct, lr = args
    torch.set_num_threads(2)
    dimensions(n)
    folder = directory(cat, n)
    sc = Scene(load(folder / "mean.pt"), SIZE)
    gt = SHAPES[cat](n, COUNT, TEST)
    ref = render(gt, HELD, EVAL)
    imgs = render(gt, SEEN, SIZE)
    seed_noise = 81230 + list(SHAPES).index(cat)
    noise = torch.randn(
        imgs.shape,
        generator=torch.Generator().manual_seed(seed_noise),
        dtype=imgs.dtype,
    )
    obs = (imgs + noise * (pct / 100)).clamp(0, 1)[:, :v] if pct else imgs[:, :v]
    cases = [("adam", -1, 0)] if pct else []
    cases.extend(("joint", s, e) for e in ([200] if pct else [8, 50]) for s in SEEDS)
    states, rows = {}, []
    for m, s, e in cases:
        model = None
        if e:
            model = solver.network()
            model.load_state_dict(load(folder / f"s{s}_e{e}.pt"))
            model.eval()
        for k, pred, sec in solve(sc, SEEN[:v], obs, m, lr, model, STEPS):
            states[m, s, e, k] = pred
            err = (render(pred, HELD, EVAL) - ref).square().mean(2) * 1000
            assert torch.isfinite(err).all()
            for i in range(COUNT):
                rows.append(
                    dict(
                        category=cat,
                        target=n,
                        n=n,
                        views=v,
                        noise_pct=pct,
                        noise_seed=seed_noise if pct else "",
                        method=m,
                        seed=s,
                        epoch=e,
                        step=k,
                        sample=i + 1,
                        mse=float(err[i].mean()),
                        batch_s=sec,
                        **{f"cam{j + 1}": a for j, a in enumerate(err[i].tolist())},
                    )
                )
    stem = EXTRA / f"{cat}_{n}_{v}_{pct}"
    torch.save(states, stem.with_suffix(".pt"))
    save_csv(stem.with_suffix(".csv"), rows)
    print(stem, len(rows), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    EXTRA.mkdir(exist_ok=True)
    lr = json.loads(Path("config.json").read_text())["lr"]
    jobs = [
        (cat, n, v, pct, lr)
        for n, pct in [(12, 0), (48, 3), (48, 8), (96, 0)]
        for v in [1, 2]
        for cat in SHAPES
    ]
    with ProcessPoolExecutor(args.workers) as pool:
        list(pool.map(job, jobs))
