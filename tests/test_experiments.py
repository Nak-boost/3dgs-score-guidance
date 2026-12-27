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
        for n in bike.COUNTS:
            data = bike.bikes(n, 3, 67100)
            self.assertEqual(data.shape, (3, n, 9))
            self.assertTrue(torch.isfinite(data).all())

    def test_large_system(self):
        rng = torch.Generator().manual_seed(123)
        j = torch.randn(2, 8, 432, dtype=torch.float64, generator=rng)
        rhs = torch.randn(2, 432, dtype=torch.float64, generator=rng)
        h = j.mT @ j
        v = bike.cholesky_step(h, rhs, 10)
        torch.testing.assert_close(v + 10 * (h @ v[..., None]).squeeze(-1), rhs)


if __name__ == "__main__":
    unittest.main()
