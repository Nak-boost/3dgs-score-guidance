"""Aggregate networks before objects. Matched changes use identical test IDs."""

import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import numpy as np
from complex_run import save_csv
from paired_run import (
    BUDGETS,
    CELLS,
    COUNT,
    EPOCHS,
    RETEST_METHODS,
    SEEDS,
    SHAPES,
    STEPS,
    conditions,
)

KEY = ("category", "target", "n", "views", "method", "epoch", "step")
MEASURES = ("mse", "psnr", "fit", "center", "batch_s")
PAIRS = [
    ("adam", "joint"),
    ("gn", "joint"),
    ("adam_prior", "joint"),
    ("adam", "gn"),
    ("adam", "adam_prior"),
    ("gn", "gaussian"),
]


def read(path):
    with path.open(encoding="utf-8-sig") as fp:
        for row in csv.DictReader(fp):
            yield {
                k: (
                    v
                    if k in ("method", "category") or not v
                    else float(v)
                    if k in MEASURES or k.startswith("cam") or k in ("loss", "seconds")
                    else int(v)
                )
                for k, v in row.items()
            }


def groups(rows, keys):
    out = defaultdict(list)
    for row in rows:
        out[tuple(row[k] for k in keys)].append(row)
    return out


def avg(rows):
    return {k: mean(r[k] for r in rows) if rows[0][k] != "" else "" for k in MEASURES}


def paired_statistics(rows, retest=False):
    results = []
    rng = np.random.default_rng(229)
    # Stratified resampling of IDs. Keep the same ID across matched detail levels.
    ix = rng.integers(COUNT, size=(4000, len(SHAPES), COUNT))
    cells = [(48, 48), (96, 96)] if retest else list(CELLS)
    pairs = (
        [
            ("adam", "adam_gauss"),
            ("adam", "gn"),
            ("gn", "gaussian"),
            ("adam_gauss", "projected"),
            ("projected", "gaussian"),
            ("adam_gauss", "gaussian"),
            ("adam", "gaussian"),
        ]
        if retest
        else PAIRS
    )
    for t, n in [*cells, (0, 0)]:
        for v in [1, 2]:
            a = [
                r
                for r in rows
                if r["views"] == v
                and r["step"] == 24
                and r["epoch"] in (0, 200)
                and ((r["target"], r["n"]) == (t, n) if t else r["target"] == r["n"])
            ]
            by = groups(a, ("method", "category", "sample"))

            def mat(m):
                return np.array(
                    [
                        [
                            mean(r["mse"] for r in by[m, c, i])
                            for i in range(1, COUNT + 1)
                        ]
                        for c in SHAPES
                    ]
                )

            for m0, m1 in pairs:
                if m1 == "gaussian" and t != n:
                    continue
                old, new = mat(m0), mat(m1)
                delta = old - new
                boot = delta[np.arange(len(SHAPES))[None, :, None], ix].mean((1, 2))
                lo, hi = np.percentile(boot, [2.5, 97.5])
                results.append(
                    dict(
                        target=t,
                        n=n,
                        views=v,
                        base=m0,
                        variant=m1,
                        before=old.mean(),
                        after=new.mean(),
                        drop=delta.mean(),
                        drop_pct=100 * delta.mean() / old.mean(),
                        wins=int((delta > 0).sum()),
                        ids=delta.size,
                        ci025=lo,
                        ci975=hi,
                    )
                )
    save_csv(Path("retest_effects.csv" if retest else "effects.csv"), results)
    return results


def retest_data():
    rows = [r for p in sorted(Path("retest").glob("*.csv")) for r in read(p)]
    expected = {
        (c, n, n, v, m, 0, k, i)
        for c in SHAPES
        for n in (48, 96)
        for v in (1, 2)
        for m in RETEST_METHODS
        for k in STEPS
        for i in range(1, COUNT + 1)
    }
    for r in rows:
        expected.remove(tuple(r[k] for k in KEY + ("sample",)))
        assert math.isclose(r["mse"], mean(r[f"cam{j}"] for j in range(1, 5)))
    assert not expected
    save_csv(Path("retest.csv"), rows)
    summary = [
        dict(
            **dict(zip(KEY, ks)),
            objects=COUNT,
            mse_sd=stdev(r["mse"] for r in rs),
            **avg(rs),
        )
        for ks, rs in groups(rows, KEY).items()
    ]
    save_csv(Path("retest_summary.csv"), summary)
    return summary, paired_statistics(rows, True)


def assemble():
    losses = [r for p in sorted(Path("data").glob("*/*/loss*.csv")) for r in read(p)]
    assert len(losses) == len(SHAPES) * len(BUDGETS) * len(SEEDS) * max(EPOCHS)
    save_csv(Path("training.csv"), losses)
    rows = []
    for cat in SHAPES:
        for t, n in CELLS:
            for v in (1, 2):
                file = f"{cat}_{t}_{n}_{v}.csv"
                part = list(read(Path("runs") / file))
                cases = list(conditions(t, n))
                if t == n:
                    part.extend(read(Path("analytic") / file))
                    cases.append(("gaussian", -1, 0))
                expected = {
                    (m, s, e, k, i)
                    for m, s, e in cases
                    for k in (STEPS + (96,) if m == "adam" else STEPS)
                    for i in range(1, COUNT + 1)
                }
                for r in part:
                    assert (cat, t, n, v) == tuple(r[k] for k in KEY[:4])
                    expected.remove(
                        tuple(
                            r[k] for k in ("method", "seed", "epoch", "step", "sample")
                        )
                    )
                    assert math.isclose(
                        r["mse"], mean(r[f"cam{j}"] for j in range(1, 5))
                    )
                    assert math.isclose(r["psnr"], 10 * math.log10(1000 / r["mse"]))
                    assert (r["center"] == "") == (t != n)
                    assert all(math.isfinite(r[k]) for k in MEASURES if r[k] != "")
                assert not expected
                rows.extend(part)
    save_csv(Path("samples.csv"), rows)
    obj = [
        dict(**dict(zip(KEY + ("sample",), ks)), seeds=len(rs), **avg(rs))
        for ks, rs in groups(rows, KEY + ("sample",)).items()
    ]
    save_csv(Path("objects.csv"), obj)
    summary = []
    for ks, rs in groups(obj, KEY).items():
        assert len(rs) == COUNT
        summary.append(
            dict(
                **dict(zip(KEY, ks)),
                objects=COUNT,
                mse_sd=stdev(r["mse"] for r in rs),
                **avg(rs),
            )
        )
    save_csv(Path("summary.csv"), summary)
    print(len(rows), "records", len(obj), "objects x settings", len(summary), "groups")
    return summary, paired_statistics(obj)


if __name__ == "__main__":
    assemble()
