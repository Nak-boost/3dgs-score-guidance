"""Check the published atlas against the raw measurements, without training."""

import csv
import json
import unittest
from pathlib import Path
from statistics import mean

BASE = Path(__file__).resolve().parents[1] / "experiments" / "examples"
ATLAS = BASE / "contrast"


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def key(r):
    return (
        r["category"],
        r["target"],
        r["n"],
        r["views"],
        r["step"],
        r.get("noise_pct", "0"),
        r["epoch"],
    )


class AtlasTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.samples = {}
        for row in read(BASE / "paired" / "samples.csv") + read(ATLAS / "extra.csv"):
            if row["method"] in ("adam", "joint"):
                k = (key(row), row["method"], row["seed"], row["sample"])
                if k in cls.samples:
                    raise ValueError(f"duplicate measurement: {k}")
                cls.samples[k] = row
        cls.groups = {key(r): r for r in read(ATLAS / "group.csv")}

    def test_group_means(self):
        self.assertEqual(len(self.groups), 216)
        for k, r in self.groups.items():
            for m, seeds in [("adam", ("-1",)), ("joint", ("0", "1"))]:
                config = (*k[:-1], "0") if m == "adam" else k
                values = [
                    float(self.samples[config, m, s, str(i)][f"cam{j}"])
                    for i in range(1, 7)
                    for s in seeds
                    for j in range(1, 5)
                ]
                self.assertAlmostEqual(mean(values), float(r[m + "_mse"]))
            self.assertAlmostEqual(
                100 * (1 - float(r["joint_mse"]) / float(r["adam_mse"])),
                float(r["drop_pct"]),
            )

    def test_picture_rows(self):
        rows = read(ATLAS / "comparisons.csv")
        self.assertEqual(len(rows), 720)
        self.assertEqual(len({(r["file"], r["row"]) for r in rows}), 720)
        self.assertEqual(set(self.groups), {key(r) for r in rows})
        for row in rows:
            k = key(row)
            for m, s in [("adam", "-1"), ("joint", row["seed"])]:
                config = (*k[:-1], "0") if m == "adam" else k
                cam = self.samples[config, m, s, row["sample"]]["cam" + row["camera"]]
                self.assertAlmostEqual(float(cam), float(row[m + "_image"]))
                self.assertAlmostEqual(
                    float(self.groups[k][m + "_mse"]), float(row[m + "_group"])
                )
            self.assertAlmostEqual(
                100 * (1 - float(row["joint_image"]) / float(row["adam_image"])),
                float(row["drop_image_pct"]),
            )
            self.assertAlmostEqual(
                float(self.groups[k]["drop_pct"]), float(row["drop_group_pct"])
            )

    def test_gallery_index(self):
        refs = json.loads((ATLAS / "index.json").read_text(encoding="utf8"))
        plates = {r["file"] for r in refs}
        self.assertEqual(len(plates), 243)
        self.assertEqual(plates, {r["file"] for r in read(ATLAS / "comparisons.csv")})
        charts = {"charts/" + p.name for p in (ATLAS / "charts").glob("*.png")}
        self.assertEqual(len(charts), 10)
        html = (ATLAS / "index.html").read_text(encoding="utf8")
        for name in plates | charts:
            self.assertTrue((ATLAS / name).is_file(), name)
            self.assertIn(name, html)
