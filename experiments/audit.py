"""Save inputs, verify raw results against their states, and rescore at 32x32."""

import csv
import io
import time
from contextlib import redirect_stdout
from pathlib import Path

import torch
from PIL import Image
from screen import base, load, model, one, put, read, source, table, three, two

from score_guidance import report
from score_guidance.experiment import COUNT, MODES, RIGS, measure
from score_guidance.families import TRAIN, UNSEEN, objects
from score_guidance.scene import HELD, Scene

stages = [base, one, two, three / "r64", three / "r128"]
categories = TRAIN + UNSEEN


def rows(p):
    with p.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


@torch.no_grad()
def audit(p):
    torch.set_num_threads(2)
    cfg = read(p / "config.json")
    t = time.perf_counter()
    fixed = p / "eval32"
    fixed.mkdir(exist_ok=True)
    data = load(p / "train.pt")
    assert torch.equal(data, source(cfg["count"]))
    for i in [0, 1]:
        assert model(p, i)[0].out_features == cfg["width"]
    check = {"size": cfg["size"], "max_metric_diff": 0, "png": {}}
    for f in (p / "figures").glob("*.png"):
        with Image.open(f) as im:
            check["png"][f.name] = im.size
            im.verify()
    assert len(check["png"]) == 6
    inputs = dict(rigs=RIGS, held=HELD, size=cfg["size"])
    for tag in ("", "assisted_"):
        raw = rows(p / (tag + "results.csv"))
        assert len(raw) == (864 if tag else 2160)
        check[tag + "rows"] = len(raw)
        states = load(p / (tag + "states.pt"))
        assert torch.equal(data.mean((0, 1)), states["mean"])
        native = Scene(states["mean"], cfg["size"])
        fixed_scene = Scene(states["mean"], 32)
        groups = {}
        for r in raw:
            key = (
                r["family"],
                r["rig"],
                int(r["views"]),
                r["method"],
                0 if r["seed"] == "shared" else int(r["seed"]),
            )
            groups.setdefault(key, []).append(r)
        assert len(groups) * COUNT == len(raw)
        for j, fam in enumerate(categories):
            if tag and fam in TRAIN:
                continue
            gt = states[fam]
            physical = objects(fam, COUNT, 31220 + j)
            assert torch.equal(gt, native.encode(physical))
            if not tag:
                inputs[fam] = dict(
                    geometry=physical,
                    held=native.render(gt, HELD)[0].reshape(
                        COUNT, 4, cfg["size"], cfg["size"]
                    ),
                    **{
                        rig: native.render(gt, cam)[0].reshape(
                            COUNT, 2, cfg["size"], cfg["size"]
                        )
                        for rig, cam in RIGS.items()
                    },
                )
            target = inputs[fam]["held"].flatten(1)
            fixed_held = fixed_scene.render(gt, HELD)[0]
            for rig, cams in RIGS.items():
                for n in (1, 2):
                    views = cams[:n]
                    y = inputs[fam][rig][:, :n].flatten(1)
                    fixed_y = fixed_scene.render(gt, views)[0]
                    for method in ["start"] + MODES:
                        for seed in (
                            [0]
                            if method in ["start", "observed", "residual_only"]
                            else [0, 1]
                        ):
                            k = (fam, rig, n, method, seed)
                            pred = states[k]
                            records = groups[k]
                            assert [int(r["id"]) for r in records] == list(range(COUNT))
                            cols = ["input_mse", "held_mse", "chamfer"]
                            saved = torch.tensor(
                                [[float(r[c]) for c in cols] for r in records],
                                dtype=torch.float64,
                            )
                            assert (
                                torch.isfinite(pred).all()
                                and torch.isfinite(saved).all()
                            )
                            # Recompute all 32x32 rows, and check a rotating object from each group at high resolution.
                            ix = (
                                slice(None)
                                if cfg["size"] == 32
                                else slice(
                                    (
                                        j + n + seed + MODES.index(method)
                                        if method in MODES
                                        else j
                                    )
                                    % COUNT,
                                    None,
                                )
                            )
                            if cfg["size"] > 32:
                                ix = slice(ix.start, ix.start + 1)
                            actual = measure(
                                native, pred[ix], views, y[ix], gt[ix], target[ix]
                            )
                            torch.testing.assert_close(
                                actual, saved[ix], atol=1e-10, rtol=1e-7
                            )
                            check["max_metric_diff"] = max(
                                check["max_metric_diff"],
                                (actual - saved[ix]).abs().max().item(),
                            )
                            values = (
                                measure(
                                    fixed_scene, pred, views, fixed_y, gt, fixed_held
                                )
                                if cfg["size"] != 32
                                else actual
                            )
                            assert torch.isfinite(values).all()
                            for row, v in zip(records, values.tolist()):
                                row.update(dict(zip(cols, v)))
        table(fixed / (tag + "results.csv"), raw)
    torch.save(inputs, p / "test_inputs.pt")
    with redirect_stdout(io.StringIO()):
        report.summarize(fixed, fixed)
    check["checked_native_rows"] = 3024 if cfg["size"] == 32 else 252
    check["rescored_rows"] = 3024
    check["seconds"] = time.perf_counter() - t
    put(p / "checks.json", check)
    print(p, check, flush=True)


def compare():
    out = []
    for p in stages:
        for row in rows(p / "eval32" / "summary.csv"):
            out.append(dict(stage=p.as_posix(), **row))
    table(Path("all_methods_eval32.csv"), out)
    bykey = {}
    joint = []
    for p in stages:
        d = {}
        native = rows(p / "summary.csv")
        for r, orig in zip(rows(p / "eval32" / "summary.csv"), native, strict=True):
            key = (r["protocol"], r["family"], r["views"])
            assert (
                key == (orig["protocol"], orig["family"], orig["views"])
                and orig["metric"] == r["metric"]
            )
            v = d.setdefault(
                key,
                dict(
                    stage=p.as_posix(),
                    protocol=key[0],
                    family=key[1],
                    views=key[2],
                    count=r["count"],
                ),
            )
            val = float(r["residual"])
            if r["metric"] == "held_mse":
                v["held_mse_eval32_x1000"] = val * 1000
                v["held_mse_native_x1000"] = float(orig["residual"]) * 1000
                if p == base:
                    bykey[key] = val
                v["improvement_pct_vs_baseline"] = (1 - val / bykey[key]) * 100
            if r["metric"] == "chamfer":
                v["chamfer"] = val
        joint.extend(d.values())
    table(Path("comparison.csv"), joint)
    for r in joint:
        if r["family"] in ["bench", "ladder", "seen"] and r["protocol"] == "main":
            print(
                r["stage"],
                r["family"],
                r["views"],
                *(
                    round(r[c], 7)
                    for c in [
                        "held_mse_eval32_x1000",
                        "improvement_pct_vs_baseline",
                        "chamfer",
                    ]
                ),
            )


if __name__ == "__main__":
    for p in stages:
        if (p / "summary.csv").exists() and not (p / "checks.json").exists():
            audit(p)
    if all((p / "checks.json").exists() for p in stages):
        compare()
