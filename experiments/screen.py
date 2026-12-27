"""Independent validation and common utilities for the three-stage study."""

import csv
import json
import math
import shutil
import time
from pathlib import Path

import torch
from torch import nn

from score_guidance import solver as s
from score_guidance.experiment import (
    HELD,
    RIGS,
    TRAIN,
    Scene,
    initialize,
    measure,
    objects,
)

base = Path("00_baseline")
one = Path("01_solver")
two = Path("02_training")
three = Path("03_resolution")
defaults = dict(
    steps=24, strength=0.18, lam=100, width=192, train_steps=1600, count=256, size=32
)


def put(p, obj):
    p.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf8")


def read(p):
    return json.loads(p.read_text(encoding="utf8"))


def load(p):
    return torch.load(p, map_location="cpu", weights_only=True)


def table(p, rows):
    with p.open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def net(width):
    return nn.Sequential(
        nn.Linear(s.D + 1, width),
        nn.SiLU(),
        nn.Linear(width, width),
        nn.SiLU(),
        nn.Linear(width, s.D),
    )


def model(p, seed):
    state = load(p / f"model_{seed}.pt")
    m = net(len(state["0.bias"]))
    m.load_state_dict(state)
    return m.eval()


def source(count):
    return torch.stack([objects(name, count, 1500 + i) for i, name in enumerate(TRAIN)])


def copy_train(src, dst):
    dst.mkdir(exist_ok=True, parents=True)
    for name in ["model_0.pt", "model_1.pt", "train.pt"]:
        shutil.copy2(src / name, dst / name)


def setup(cfg):
    s.STEPS = cfg["steps"]
    s.STRENGTH = cfg["strength"]


@torch.no_grad()
def validate(p, cfg, folder, name):
    t = time.perf_counter()
    data = load(p / "train.pt")
    sc = Scene(data.mean((0, 1)))
    templates = sc.encode(data.mean(1))
    m = model(p, 0)
    setup(cfg)
    rows = []
    states = {"mean": sc.mean, "templates": templates}
    for j, c in enumerate(TRAIN):
        gt = sc.encode(objects(c, 8, 92810 + j))
        states[c] = gt
        held = sc.render(gt, HELD)[0]
        for n in (1, 2):
            views = RIGS["original"][:n]
            images = sc.render(gt, views)[0]
            x, _ = initialize(sc, templates, views, images)
            z = s.solve(sc, x, views, images, m, "residual", lam=cfg["lam"])
            states[c, n] = z
            metrics = measure(sc, z, views, images, gt, held)
            assert torch.isfinite(metrics).all()
            for i, (inp, v, cd) in enumerate(metrics.tolist()):
                rows.append(
                    dict(
                        run=name,
                        family=c,
                        id=i,
                        views=n,
                        input_mse=inp,
                        held_mse=v,
                        chamfer=cd,
                    )
                )
    table(folder / (name + ".csv"), rows)
    torch.save(states, folder / (name + ".pt"))
    a, b = [
        sum(r["held_mse"] for r in rows if r["views"] == n) / 24 * 1000 for n in [1, 2]
    ]
    result = dict(
        run=name,
        **cfg,
        mse1_x1000=a,
        mse2_x1000=b,
        score=math.sqrt(a * b),
        seconds=time.perf_counter() - t,
    )
    print(
        name,
        round(a, 6),
        round(b, 6),
        round(result["score"], 6),
        round(result["seconds"], 1),
        flush=True,
    )
    return result


if __name__ == "__main__":
    torch.set_num_threads(2)
    start = time.perf_counter()
    put(base / "config.json", defaults)
    src = source(256)
    assert torch.equal(src.mean((0, 1)), load(base / "states.pt")["mean"])
    torch.save(src, base / "train.pt")
    copy_train(base, one)
    folder = one / "validation"
    folder.mkdir(exist_ok=True)
    trials = [
        (24, 0.18, 100),
        (24, 0.36, 100),
        (24, 0.18, 600),
        (24, 0.36, 600),
        (24, 0.27, 300),
        (36, 0.27, 300),
        (36, 0.36, 600),
        (50, 0.36, 600),
        (100, 0.36, 600),
        (50, 0.18, 600),
    ]
    rows = []
    for i, (steps, strength, lam) in enumerate(trials):
        cfg = dict(defaults, steps=steps, strength=strength, lam=lam)
        rows.append(validate(one, cfg, folder, f"S{i:02}"))
        table(one / "validation.csv", rows)
    best = min(r["score"] for r in rows)
    choice = min(
        (r for r in rows if r["score"] <= 1.05 * best),
        key=lambda r: (r["steps"], r["score"]),
    )
    put(one / "config.json", {k: choice[k] for k in defaults})
    put(
        one / "selection.json",
        dict(**choice, screen_seconds=time.perf_counter() - start),
    )
    print("SELECTED", choice)
