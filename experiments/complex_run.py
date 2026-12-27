"""Paired multibudget reconstruction on three synthetic categories."""

import argparse
import csv
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from statistics import mean, stdev

import torch
from bike import EVAL, SIZE, TEST, config, render
from complex_shapes import BUDGETS, SHAPES

from score_guidance import solver
from score_guidance.scene import HELD, SEEN, Scene

NETWORK_SEEDS = (0, 1)
ROOT = Path("data")


def save_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def protocol():
    return dict(
        categories=list(SHAPES),
        budgets=list(BUDGETS),
        network_seeds=list(NETWORK_SEEDS),
        target=192,
        train_count=512,
        test_count=TEST,
        train_seed=4388,
        test_seed=67100,
        input_cameras=SEEN,
        held_cameras=HELD,
        input_size=SIZE,
        eval_size=EVAL,
        warmup_steps=4,
        updates=solver.STEPS,
        lam=10.0,
        strength=solver.STRENGTH,
        train_steps=1600,
        width=192,
        pixel_scale=(32 / SIZE) ** 2,
        torch=str(torch.__version__),
    )


def run_category(category):
    torch.set_num_threads(2)
    gen = SHAPES[category]
    dest = ROOT / category
    dest.mkdir(parents=True, exist_ok=True)
    gt = gen(192, TEST, 67100)
    images = render(gt, SEEN, SIZE)
    target = render(gt, HELD, EVAL)
    torch.save(
        dict(gt=gt, inputs=images, held=target, seen=SEEN, cameras=HELD),
        dest / "inputs.pt",
    )
    for n in BUDGETS:
        folder = dest / f"n{n}"
        folder.mkdir(exist_ok=True)
        config(n)
        training = gen(n, 512, 4388)
        torch.save(training, folder / "train.pt")
        sc = Scene(training.mean(0), SIZE)
        data = sc.encode(training)
        t = time.perf_counter()
        y = images.flatten(1)
        initial = data.new_zeros(TEST, 9 * n)
        x = initial.clone()
        for _ in range(4):
            H, g = solver.linearize(sc, x, SEEN, y)
            x += solver.project(H, -g, 1.0)
        warmup_time = time.perf_counter() - t
        torch.save(
            dict(mean=sc.mean, initial=sc.params(initial), warm=sc.params(x)),
            folder / "init.pt",
        )
        for seed in NETWORK_SEEDS:
            out = folder / f"seed{seed}"
            out.mkdir(exist_ok=True)
            if (out / "scores.csv").exists():
                print("Reuse", out, flush=True)
                continue
            losses = []
            t = time.perf_counter()
            model = solver.train(data, seed, losses=losses)
            training_time = time.perf_counter() - t
            assert len(losses) == 1600 and torch.isfinite(torch.tensor(losses)).all()
            torch.save(model.state_dict(), out / "model.pt")
            save_csv(
                out / "loss.csv",
                [dict(step=i + 1, loss=a) for i, a in enumerate(losses)],
            )
            print(category, n, seed, "trained", round(training_time, 2), flush=True)
            t = time.perf_counter()
            z = solver.solve(sc, x, SEEN, y, model, "residual", lam=10.0)
            solve_time = time.perf_counter() - t
            pred = sc.params(z)
            actual = render(pred, HELD, EVAL)
            fit = render(pred, SEEN, SIZE)
            held = (actual - target).square().mean((-1, -2)) * 1000
            seen = (fit - images).square().mean((-1, -2)) * 1000
            assert torch.isfinite(held).all() and torch.isfinite(seen).all()
            torch.save(dict(pred=pred, held=actual, fit=fit), out / "states.pt")
            rows = []
            for i in range(TEST):
                rows.append(
                    dict(
                        category=category,
                        gaussians=n,
                        seed=seed,
                        sample=i,
                        train_s=training_time,
                        warmup_s=warmup_time,
                        solve_s=solve_time,
                        input_mse_x1000=seen[i].mean().item(),
                        held_mse_x1000=held[i].mean().item(),
                        **{f"held_{j + 1}": v for j, v in enumerate(held[i].tolist())},
                    )
                )
            save_csv(out / "scores.csv", rows)
            print(
                category,
                n,
                seed,
                "MSE",
                round(float(held.mean()), 6),
                "solve",
                round(solve_time, 2),
                flush=True,
            )
    return category


def summarize():
    rows = []
    stats = []
    for category in SHAPES:
        for n in BUDGETS:
            group = []
            for seed in NETWORK_SEEDS:
                p = ROOT / category / f"n{n}" / f"seed{seed}" / "scores.csv"
                with p.open() as f:
                    values = list(csv.DictReader(f))
                assert [int(r["sample"]) for r in values] == list(range(TEST))
                group.extend(values)
            rows.extend(group)
            means = [
                mean(float(r["held_mse_x1000"]) for r in group if int(r["sample"]) == i)
                for i in range(TEST)
            ]
            if n == 12:
                baseline = mean(means)
            stats.append(
                dict(
                    category=category,
                    gaussians=n,
                    objects=TEST,
                    seeds=len(NETWORK_SEEDS),
                    held_mse_x1000=mean(means),
                    object_sd_x1000=stdev(means),
                    improvement_vs_12_pct=100 * (1 - mean(means) / baseline),
                    input_mse_x1000=mean(float(r["input_mse_x1000"]) for r in group),
                    train_s_per_seed=mean(float(r["train_s"]) for r in group),
                    solve_s_per_batch_with_warmup=mean(
                        float(r["warmup_s"]) + float(r["solve_s"]) for r in group
                    ),
                )
            )
    save_csv(Path("samples.csv"), rows)
    save_csv(Path("summary.csv"), stats)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    cfg = Path("config.json")
    text = json.dumps(protocol(), indent=2)
    if cfg.exists() and cfg.read_text() != text:
        raise RuntimeError("Use a fresh directory for a new protocol")
    cfg.write_text(text)
    start = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for f in as_completed([pool.submit(run_category, c) for c in SHAPES]):
            print("Finished", f.result(), flush=True)
    summarize()
    print("Total wall seconds", time.perf_counter() - start)
