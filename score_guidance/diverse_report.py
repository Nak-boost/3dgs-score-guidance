"""Summaries of the varied-chair study: python -m score_guidance.diverse_report DIR"""

import csv
import gzip
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from .diverse import NEW_KINDS, TRAIN_KINDS
from .robustness import HARM, REPAIR

GROUPS = {"plain": ["plain"], "seen": TRAIN_KINDS, "new": NEW_KINDS}


def load(folder):
    """Held-out error of each chair, averaged over cameras and seeds."""
    cell, strength = defaultdict(list), defaultdict(set)
    paths = sorted(p for p in Path(folder).glob("n*.csv*") if p.name[1].isdigit())
    for path in paths:
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt") as f:
            for r in csv.DictReader(f):
                method = (int(r["gaussians"]), r["prior"], int(r["kinds"]), int(r["trust"]))
                views = int(r["views"])
                cell[method, views, r["condition"], int(r["id"])].append(
                    float(r["held_mse"]) * 1000
                )
                strength[method].add(float(r["strength"]))
    table = defaultdict(dict)
    for (method, views, kind, i), values in cell.items():
        table[method, views][kind, i] = float(np.mean(values))
    return table, strength


def pick(table, method, views, kinds):
    rows = table[method, views]
    return np.array([rows[k] for k in sorted(rows) if k[0] in kinds])


def interval(diff, seed=0, rounds=4000):
    """95% bootstrap interval of a mean paired difference."""
    rng = np.random.default_rng(seed)
    means = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(rounds)]
    return np.quantile(means, [0.025, 0.975])


def main(folder):
    table, strength = load(folder)
    rows = []
    for method, views in sorted(table):
        for group, kinds in {**GROUPS, **{k: [k] for k in NEW_KINDS}}.items():
            a = pick(table, method, views, kinds)
            b = pick(table, (method[0], "none", 0, 0), views, kinds)
            low, high = interval(a - b)
            rows.append(
                dict(
                    zip(("gaussians", "prior", "kinds", "trust"), method),
                    strength="/".join(map(str, sorted(strength[method]))),
                    views=views, group=group, chairs=len(a),
                    mse=a.mean(), none=b.mean(), change=a.mean() / b.mean() - 1,
                    diff_low=low, diff_high=high,
                    repair=(a <= REPAIR * b).mean(), harm=(~(a <= HARM * b)).mean(),
                )
            )
    with (Path(folder) / "summary.csv").open("w", newline="") as f:
        out = csv.DictWriter(f, rows[0])
        out.writeheader()
        for r in rows:
            out.writerow({k: f"{v:.5g}" if isinstance(v, float) else v for k, v in r.items()})
    for views in (1, 2):
        print(f"\n{views} photo(s): MSE x1000, change vs no prior, repair / harm")
        for r in rows:
            if r["views"] == views and r["group"] in GROUPS:
                if r["group"] == "plain":
                    print(f"\nN={r['gaussians']:2} {r['prior']:11} kinds={r['kinds']} "
                          f"trust={r['trust']} s={r['strength']:12}", end="")
                print(f" | {r['group']:5} {r['mse']:6.2f} {100 * r['change']:+4.0f}% "
                      f"{100 * r['repair']:3.0f}/{100 * r['harm']:2.0f}", end="")
        print()
    return table


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/diverse")
