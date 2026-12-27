"""Run the repository protocol in resumable, isolated family/rig jobs."""

import csv
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stdout
from pathlib import Path

import torch
from screen import load, model, put, read, setup, table

from score_guidance import experiment as e
from score_guidance import figures, report
from score_guidance.experiment import RIGS
from score_guidance.families import TRAIN, UNSEEN
from score_guidance.scene import Scene


def job(p, cfg, tag, fam, rig):
    torch.set_num_threads(1)
    sub = p / "parts" / (tag + fam + "_" + rig)
    sub.mkdir(exist_ok=True, parents=True)
    done = sub / "complete.json"
    key = dict(config=cfg, variant=read(p / "selection.json")["run"])
    if done.exists() and read(done) == key:
        return sub.name
    setup(cfg)
    if cfg["size"] > 32:
        import compact

        compact.enable(cfg.get("pixel_weight", 1.0))
    src = load(p / "train.pt")
    sc = Scene(src.mean((0, 1)), cfg["size"])
    e.DEST = sub
    with (sub / "run.log").open("w") as f, redirect_stdout(f):
        e.run(
            sc,
            sc.encode(src.mean(1)),
            [model(p, i) for i in (0, 1)],
            bool(tag),
            fam,
            cfg["lam"],
            {rig: RIGS[rig]},
        )
    put(done, key)
    return sub.name


def run(p, workers=5):
    start = time.perf_counter()
    cfg = read(p / "config.json")
    jobs = [
        (p, cfg, tag, fam, rig)
        for rig in RIGS
        for tag in ("", "assisted_")
        for fam in (UNSEEN if tag else TRAIN + UNSEEN)
    ]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(job, *j) for j in jobs]
        for i, f in enumerate(as_completed(futures)):
            print(
                f.result(),
                i + 1,
                "/",
                len(jobs),
                round(time.perf_counter() - start, 1),
                "s",
                flush=True,
            )
    for tag in ("", "assisted_"):
        states = {}
        rows = []
        for fam in UNSEEN if tag else TRAIN + UNSEEN:
            for rig in RIGS:
                sub = p / "parts" / (tag + fam + "_" + rig)
                with (sub / (tag + "results.csv")).open() as f:
                    rows.extend(csv.DictReader(f))
                part = load(sub / (tag + "states.pt"))
                for k, v in part.items():
                    if k in states:
                        assert torch.equal(states[k], v)
                    states[k] = v
        assert len(rows) == (864 if tag else 2160)
        table(p / (tag + "results.csv"), rows)
        torch.save(states, p / (tag + "states.pt"))
    torch.set_num_threads(2)
    figures.SIZE = cfg["size"]
    report.summarize(p, p)
    report.figure(p)
    put(
        p / "timing.json",
        dict(evaluation_seconds=time.perf_counter() - start, workers=workers),
    )
    print("Done", p, read(p / "timing.json"))


if __name__ == "__main__":
    run(Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 5)
