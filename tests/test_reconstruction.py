"""Numerical checks and reference-data validation. No training required."""

import contextlib
import csv
import io
import tempfile
import unittest
from pathlib import Path

import torch

from score_guidance.families import objects
from score_guidance.report import per_object, summarize
from score_guidance.scene import SEEN, Scene
from score_guidance.solver import linearize, project


class ReconstructionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        truth = objects("chair", 2, 409)
        cls.scene = Scene(truth.mean(0))
        cls.x = cls.scene.encode(truth)
        cls.d = torch.randn(
            cls.x.shape,
            generator=torch.Generator().manual_seed(123),
            dtype=torch.float64,
        )

    def test_jacobian(self):
        h = 1e-5
        jac = self.scene.render(self.x, SEEN, True)[1]
        plus = self.scene.render(self.x + h * self.d, SEEN)[0]
        minus = self.scene.render(self.x - h * self.d, SEEN)[0]
        numeric = (plus - minus) / (2 * h)
        exact = (jac @ self.d.unsqueeze(-1)).squeeze(-1)
        self.assertLess(float((numeric - exact).norm() / exact.norm()), 1e-6)

    def test_residual_update(self):
        images = self.scene.render(self.x.flip(0), SEEN)[0]
        H, g = linearize(self.scene, self.x, SEEN, images)
        expected = self.d - 100 * g
        step = project(H, expected, 100)
        actual = step + 100 * (H @ step.unsqueeze(-1)).squeeze(-1)
        torch.testing.assert_close(actual, expected, rtol=1e-8, atol=1e-9)

    def test_paired_ablations(self):
        source = Path(__file__).resolve().parents[1] / "results"
        with (source / "results.csv").open() as f:
            keyed = {
                (r["family"], r["views"], r["id"], r["rig"], r["method"], r["seed"]): r
                for r in csv.DictReader(f)
            }
        for n, expected in [("1", (36, 36, 32)), ("2", (35, 36, 36))]:
            data = per_object(keyed, ("chair", "table", "shelf"), n, "held_mse")
            changes = [
                ("residual_only", "residual"),
                ("raw", "projected"),
                ("projected", "residual"),
            ]
            counts = tuple(
                sum(v < u for u, v in zip(data[a], data[b])) for a, b in changes
            )
            self.assertEqual(counts, expected)

    def test_reference_summary(self):
        source = Path(__file__).resolve().parents[1] / "results"
        with (
            tempfile.TemporaryDirectory() as tmp,
            contextlib.redirect_stdout(io.StringIO()),
        ):
            summarize(source, Path(tmp))
            with (
                (source / "summary.csv").open() as ref,
                (Path(tmp) / "summary.csv").open() as out,
            ):
                ref_rows = list(csv.reader(ref))
                out_rows = list(csv.reader(out))
                self.assertEqual(len(out_rows), len(ref_rows))
                self.assertEqual(out_rows[0], ref_rows[0])
                for row, expected in zip(out_rows[1:], ref_rows[1:]):
                    self.assertEqual(row[:4], expected[:4])
                    self.assertEqual(row[10:], expected[10:])
                    for value, target in zip(row[4:10], expected[4:10]):
                        self.assertAlmostEqual(float(value), float(target), places=12)
