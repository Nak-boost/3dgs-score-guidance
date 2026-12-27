"""Small checks for the staged study and the higher-dimensional bicycle solve."""

import sys
import unittest
from pathlib import Path

import torch

from score_guidance import solver
from score_guidance.families import objects
from score_guidance.scene import SEEN, Scene

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
try:
    import bike
    import compact
    import complex_shapes
finally:
    sys.path.pop(0)


class ExperimentsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_compact_equations(self):
        data = objects("shelf", 3, 2814)
        for size in (32, 64, 128):
            sc = Scene(data.mean(0), size)
            x = sc.encode(data)
            target = sc.render(x.flip(0), SEEN)[0]
            expected = solver.linearize(sc, x, SEEN, target)
            actual = compact.compact(sc, x, SEEN, target)
            for a, b in zip(actual, expected):
                torch.testing.assert_close(a, b, atol=1e-10, rtol=1e-10)

    def test_template_sizes(self):
        for category, gen in complex_shapes.SHAPES.items():
            for n in complex_shapes.BUDGETS:
                with self.subTest(category=category, n=n):
                    data = gen(n, 3, 67100)
                    self.assertEqual(data.shape, (3, n, 9))
                    self.assertTrue(torch.isfinite(data).all())
                    self.assertTrue(torch.equal(data, gen(n, 3, 67100)))
                    self.assertFalse(torch.equal(data[0], data[1]))

    def test_high_budget_compact(self):
        from unittest.mock import patch
        from score_guidance import scene

        n = 192
        data = complex_shapes.planes(n, 1, 32)
        with (
            patch.object(scene, "N", n),
            patch.object(compact, "N", n),
            patch.object(compact, "D", 9 * n),
        ):
            sc = Scene(data[0], 12)
            x = sc.encode(data)
            target = sc.render(x + 0.07, SEEN)[0]
            for a, b in zip(
                compact.compact(sc, x, SEEN, target),
                solver.linearize(sc, x, SEEN, target),
            ):
                torch.testing.assert_close(a, b, atol=1e-10, rtol=1e-10)

    def test_large_system(self):
        rng = torch.Generator().manual_seed(123)
        j = torch.randn(2, 8, 432, dtype=torch.float64, generator=rng)
        rhs = torch.randn(2, 432, dtype=torch.float64, generator=rng)
        h = j.mT @ j
        v = bike.cholesky_step(h, rhs, 10)
        torch.testing.assert_close(v + 10 * (h @ v[..., None]).squeeze(-1), rhs)


if __name__ == "__main__":
    unittest.main()
