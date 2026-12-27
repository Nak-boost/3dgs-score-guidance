"""Two seeds, three widths and a retained 1600-step checkpoint for the data-only comparison."""

import math
import shutil
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import torch
from screen import copy_train, load, net, one, put, read, source, table, two, validate

from score_guidance.scene import Scene


def fit(width, seed):
    torch.set_num_threads(1)
    start = time.perf_counter()
    folder = two / "trials"
    src = load(two / "train.pt")
    sc = Scene(src.mean((0, 1)))
    x = sc.encode(src.flatten(0, 1))
    torch.manual_seed(seed)
    m = net(width)
    opt = torch.optim.AdamW(m.parameters(), lr=0.002)
    loss_rows = []
    for i in range(1, 5001):
        clean = x[torch.randint(len(x), (96,))].float()
        scale = torch.empty(96, 1).uniform_(math.log(0.045), math.log(0.7))
        eps = torch.randn_like(clean)
        pred = m(torch.cat([clean + eps * scale.exp(), scale], 1))
        loss = (pred - eps).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        loss_rows.append(dict(step=i, loss=loss.item()))
        if i in (1600, 5000):
            dest = folder / f"w{width}_t{i}"
            dest.mkdir(exist_ok=True)
            torch.save(m.state_dict(), dest / f"model_{seed}.pt")
            table(dest / f"loss_{seed}.csv", loss_rows)
            put(dest / f"time_{seed}.json", dict(seconds=time.perf_counter() - start))
    return (width, seed, round(time.perf_counter() - start, 2))


def main():
    torch.set_num_threads(2)
    start = time.perf_counter()
    (two / "trials").mkdir(parents=True, exist_ok=True)
    folder = two / "validation"
    folder.mkdir(exist_ok=True)
    torch.save(source(1024), two / "train.pt")
    widths = [192, 256, 384]
    with ProcessPoolExecutor(max_workers=4) as pool:
        tasks = [pool.submit(fit, w, i) for w in reversed(widths) for i in [0, 1]]
        for t in as_completed(tasks):
            print("Trained", t.result(), flush=True)
    elapsed = time.perf_counter() - start
    cfg1 = read(one / "config.json")
    rows = [validate(one, cfg1, folder, "previous")]
    for width in widths:
        for steps in (1600, 5000):
            name = f"w{width}_t{steps}"
            dest = two / "trials" / name
            shutil.copy2(two / "train.pt", dest / "train.pt")
            cfg = dict(cfg1, train_steps=steps, width=width, count=1024)
            put(dest / "config.json", cfg)
            rows.append(validate(dest, cfg, folder, name))
            table(two / "validation.csv", rows)
    widened = [r for r in rows if r["train_steps"] == 5000 and r["width"] > 192]
    choice = min(widened, key=lambda r: r["score"])
    src = two / "trials" / choice["run"]
    copy_train(src, two)
    for f in src.glob("loss_*.csv"):
        shutil.copy2(f, two / f.name)
    put(two / "config.json", read(src / "config.json"))
    put(
        two / "selection.json",
        dict(
            **choice, train_seconds=elapsed, screen_seconds=time.perf_counter() - start
        ),
    )
    print("SELECTED", choice, flush=True)


if __name__ == "__main__":
    main()
