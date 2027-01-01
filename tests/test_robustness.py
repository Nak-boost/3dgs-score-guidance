"""Checks for the chair generator of the robustness study."""

import unittest

import torch

from score_guidance.robustness import CONDITIONS, CROOKED, chair, leg_terms
from score_guidance.scene import SEEN, Scene, chairs


class RobustnessTest(unittest.TestCase):
    def test_familiar_chair_is_the_original_generator(self):
        for seed in range(5):
            torch.testing.assert_close(chair("familiar", 1, seed), chairs(1, seed))

    def test_all_shapes_are_valid(self):
        for name in {c.split("+")[0] for c in CONDITIONS}:
            g = chair(name, 50, 1)
            self.assertEqual(tuple(g.shape), (50, 12, 9))
            self.assertTrue(g.isfinite().all())

    def test_only_one_foot_moves(self):
        for name, shift in CROOKED.items():
            a, b = chair(name, 20, 2), chair(name, 20, 2, straight=True)
            torch.testing.assert_close(b, chair("familiar", 20, 2))
            moved = (a - b)[:, :, :3].norm(dim=2)
            self.assertTrue(((moved > 1e-9).sum(1) == 1).all())
            # The centre moves half as far as the foot.
            torch.testing.assert_close(
                moved.amax(1), torch.full((20,), shift / 2, dtype=torch.float64)
            )

    def test_perfect_and_straightened_legs(self):
        a, b = chair("crooked_0.20", 20, 2), chair("crooked_0.20", 20, 2, straight=True)
        scene = Scene(b.mean(0))
        gt, plain = scene.encode(a), scene.encode(b)
        perfect = leg_terms(scene, gt, gt, plain, SEEN[0])
        torch.testing.assert_close(perfect[:, 0], perfect[:, 1])
        torch.testing.assert_close(perfect[:, 2], perfect[:, 3])
        erased = leg_terms(scene, plain, gt, plain, SEEN[0])
        self.assertLess(float(erased[:, [0, 2]].abs().max()), 1e-12)


if __name__ == "__main__":
    unittest.main()
