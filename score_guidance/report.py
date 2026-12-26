"""Per-object statistics and a fixed selection of held-out renderings."""

import csv
import math
from statistics import mean

from .experiment import COUNT, DEST, MODES, RIGS, TRAIN, UNSEEN
from .figures import plot_results


def per_object(keyed, group, n, metric):
    """Average camera rigs and model seeds before comparing objects."""
    data = {}
    for m in ["start", *MODES]:
        seeds = (
            ["shared"] if m in ("start", "observed", "residual_only") else ["0", "1"]
        )
        data[m] = [
            mean(
                float(keyed[c, n, str(i), rig, m, s][metric])
                for rig in RIGS
                for s in seeds
            )
            for c in group
            for i in range(COUNT)
        ]
    return data


def summarize(source=DEST, output=DEST):
    metrics = ("input_mse", "held_mse", "chamfer")
    methods = ["start", *MODES]
    with (output / "summary.csv").open("w", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(
            [
                "protocol",
                "family",
                "views",
                "metric",
                *methods,
                "wins_over_raw",
                "wins_over_projected",
                "wins_over_residual_only",
                "count",
            ]
        )
        for tag, families in [("", TRAIN + UNSEEN), ("assisted_", UNSEEN)]:
            with (source / f"{tag}results.csv").open() as f:
                rows = list(csv.DictReader(f))
            keyed = {
                (r["family"], r["views"], r["id"], r["rig"], r["method"], r["seed"]): r
                for r in rows
            }
            assert len(keyed) == len(rows) == len(families) * 2 * COUNT * len(RIGS) * 9
            for n in ("1", "2"):
                by_type = [(c, [c]) for c in families]
                if not tag:
                    by_type.append(("seen", TRAIN))
                for family, group in by_type:
                    for metric in metrics:
                        data = per_object(keyed, group, n, metric)
                        wins = [
                            sum(a < b for a, b in zip(data["residual"], data[m]))
                            for m in ["raw", "projected", "residual_only"]
                        ]
                        vals = [mean(data[m]) for m in methods]
                        assert all(math.isfinite(v) for v in vals)
                        writer.writerow(
                            [
                                tag.rstrip("_") or "main",
                                family,
                                n,
                                metric,
                                *vals,
                                *wins,
                                len(group) * COUNT,
                            ]
                        )
                        if metric == "held_mse":
                            print(
                                tag,
                                family,
                                n,
                                metric,
                                *[round(v * 1000, 4) for v in vals],
                                wins,
                            )


def figure(source=DEST):
    with (source / "results.csv").open() as f:
        keyed = {
            (r["family"], r["views"], r["id"], r["rig"], r["method"], r["seed"]): r
            for r in csv.DictReader(f)
        }
    pairs = {n: per_object(keyed, TRAIN, str(n), "held_mse") for n in (1, 2)}
    plot_results(source, pairs)


if __name__ == "__main__":
    summarize()
    figure()
