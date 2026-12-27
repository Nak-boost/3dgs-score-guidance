"""Train one denoising trajectory per category, budget and seed, with true epochs."""

import argparse
import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch
from complex_run import save_csv
from complex_shapes import SHAPES
from score_guidance import solver
from score_guidance.scene import Scene

BUDGETS = (12, 48, 96)
EPOCHS = (8, 50, 200)
SEEDS = (0, 1)
TRAIN, VALID, TEST = 4388, 82215, 91027


def train(category):
    torch.set_num_threads(1)
    for n in BUDGETS:
        folder = Path("data") / category / str(n)
        folder.mkdir(parents=True, exist_ok=True)
        samples = SHAPES[category](n, 512, TRAIN)
        sc = Scene(samples.mean(0))
        x = sc.encode(samples).float()
        solver.D = n * 9
        torch.save(sc.mean, folder / "mean.pt")
        for seed in SEEDS:
            torch.manual_seed(seed)
            model = solver.network()
            opt = torch.optim.AdamW(model.parameters(), lr=0.002)
            history = []
            start = time.perf_counter()
            for epoch in range(1, EPOCHS[-1] + 1):
                losses = []
                for ids in torch.randperm(len(x)).split(64):
                    clean = x[ids]
                    log_s = torch.empty(len(ids), 1).uniform_(
                        math.log(0.045), math.log(0.7)
                    )
                    eps = torch.randn_like(clean)
                    pred = model(torch.cat([clean + eps * log_s.exp(), log_s], 1))
                    loss = (pred - eps).square().mean()
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                    losses.append(loss.item())
                assert math.isfinite(sum(losses))
                history.append(
                    dict(
                        category=category,
                        n=n,
                        seed=seed,
                        epoch=epoch,
                        steps=epoch * 8,
                        loss=sum(losses) / 8,
                        seconds=time.perf_counter() - start,
                    )
                )
                if epoch in EPOCHS:
                    torch.save(model.state_dict(), folder / f"s{seed}_e{epoch}.pt")
            save_csv(folder / f"loss{seed}.csv", history)
            print(category, n, seed, history[-1], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=3)
    with ProcessPoolExecutor(parser.parse_args().workers) as pool:
        list(pool.map(train, SHAPES))
