"""Checks for the varied chairs and the single-precision renderer."""

import unittest

import torch

from score_guidance import diverse as d
from score_guidance import scene as old
from score_guidance import trust
from score_guidance.robustness import chair


class DiverseTest(unittest.TestCase):
    def test_plain_chair_is_unchanged(self):
        torch.testing.assert_close(d.chairs("plain", 20, 3, 1), chair("familiar", 20, 3))

    def test_every_kind_moves_only_its_own_bars(self):
        moved = {  # bars that may differ from the plain chair
            "crooked": range(4), "short": range(4), "skew_back": range(8, 12),
            "bar_tilt": range(10, 12), "splay": range(2), "twist_back": range(8, 12),
            "recline": range(8, 12),
        }
        for kind in d.TRAIN_KINDS + d.NEW_KINDS:
            for split in (1, 2, 4):
                g = d.chairs(kind, 30, 3, split)
                self.assertEqual(tuple(g.shape), (30, 12 * split, 9))
                self.assertTrue(g.isfinite().all())
            diff = (d.chairs(kind, 30, 3, 1) - d.chairs("plain", 30, 3, 1)).abs()
            bars = set((diff.amax((0, 2)) > 1e-9).nonzero().flatten().tolist())
            self.assertTrue(bars, kind)
            self.assertLessEqual(bars, set(moved.get(kind, range(12))), kind)

    def test_matches_original_solver(self):
        g = d.chairs("plain", 6, 3, 1)
        a = old.Scene(g.mean(0))
        b = d.Scene(g.mean(0), "cpu", torch.float64)
        x, views = a.encode(g), old.SEEN
        images = a.render(x, views)[0]
        torch.testing.assert_close(images, b.render(x, views)[0])
        ours = d.solve(b, x.flip(0), views, images)
        theirs = trust.solve(a, x.flip(0), views, images, mode="none")
        torch.testing.assert_close(ours, theirs, rtol=1e-5, atol=1e-5)

    def test_single_precision_is_enough(self):
        mean = d.chairs("plain", 64, 1500, 2).mean(0)
        g, err = d.chairs("lean", 8, 77, 2), []
        for dtype in (torch.float64, torch.float32):
            s = d.Scene(mean, "cpu", dtype)
            x = s.encode(g)
            images = s.render(x, old.SEEN[:1])[0]
            start = d.initialize(s, torch.zeros_like(x[:1]), old.SEEN[:1], images)
            y = d.solve(s, start, old.SEEN[:1], images)
            gap = s.render(y, old.HELD)[0] - s.render(x, old.HELD)[0]
            err.append(gap.square().mean().item())
        self.assertLess(abs(err[1] / err[0] - 1), 0.02)

    def test_jacobian_with_split_bars(self):
        g = d.chairs("skew_back", 3, 5, 4)
        s = d.Scene(g.mean(0), "cpu", torch.float64)
        x = s.encode(g)
        v = torch.randn(x.shape, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
        J = s.render(x, old.SEEN, True)[1]
        up, down = [s.render(x + e * v, old.SEEN)[0] for e in (1e-5, -1e-5)]
        exact = (J @ v[..., None])[..., 0]
        self.assertLess(float(((up - down) / 2e-5 - exact).norm() / exact.norm()), 1e-5)


if __name__ == "__main__":
    unittest.main()
