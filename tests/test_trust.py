"""Checks for the follow-up study. No training required."""

import itertools
import unittest

import torch

from score_guidance.families import TRAIN, objects
from score_guidance.scene import SEEN, Scene
from score_guidance.solver import solve as original
from score_guidance.trust import (
    GaussianPrior, align_slots, assign, calibrate, shuffle_slots, solve,
)


class TrustTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        src = [objects(c, 128, 1500 + j) for j, c in enumerate(TRAIN)]
        cls.scene = Scene(torch.stack(src).mean((0, 1)))
        cls.data = [cls.scene.encode(s) for s in src]
        cls.templates = torch.stack([d.mean(0) for d in cls.data])
        cls.x = cls.scene.encode(objects("chair", 3, 409))

    def test_assignment_is_optimal(self):
        rng = torch.Generator().manual_seed(1)
        for _ in range(20):
            c = torch.rand(6, 6, generator=rng, dtype=torch.float64)
            best = min(
                sum(c[i, p[i]].item() for i in range(6))
                for p in itertools.permutations(range(6))
            )
            got = assign(c.tolist())
            self.assertEqual(sorted(got), list(range(6)))
            self.assertAlmostEqual(sum(c[i, got[i]].item() for i in range(6)), best)

    def test_shuffle_keeps_image_and_align_restores_order(self):
        y = shuffle_slots(self.scene, self.x, 3)
        self.assertGreater(float((y - self.x).abs().max()), 0.1)
        torch.testing.assert_close(
            self.scene.render(y, SEEN)[0], self.scene.render(self.x, SEEN)[0]
        )
        torch.testing.assert_close(align_slots(self.scene, y, self.templates), self.x)

    def test_matches_original_solver(self):
        images = self.scene.render(self.x.flip(0), SEEN)[0]
        zero = lambda inp: torch.zeros(len(inp), 108)  # noqa: E731
        a = original(self.scene, self.x, SEEN, images, zero, "residual")
        b = solve(self.scene, self.x, SEEN, images, mode="none")
        torch.testing.assert_close(a, b)

    def test_single_gaussian_denoiser(self):
        prior = GaussianPrior([self.data[0]])
        sigma, clean = 0.3, self.data[0]
        cov = torch.cov(clean.T) + sigma**2 * torch.eye(108, dtype=torch.float64)
        delta = (self.x - clean.mean(0)).T
        expected = sigma * torch.linalg.solve(cov, delta).T
        torch.testing.assert_close(prior(self.x, sigma), expected)

    def test_trust_is_inactive_on_familiar_and_active_on_strange(self):
        prior = GaussianPrior(self.data)
        limit = calibrate(prior, torch.cat(self.data))
        views = SEEN[:1]
        for name, same in (("chair", True), ("ladder", False)):
            x = self.scene.encode(objects(name, 2, 5))
            images = self.scene.render(x, views)[0]
            a = solve(self.scene, x, views, images, prior)
            b = solve(self.scene, x, views, images, prior, limit=limit, power=4)
            self.assertEqual(torch.allclose(a, b), same)


if __name__ == "__main__":
    unittest.main()
