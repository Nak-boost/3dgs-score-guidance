"""Checks for the second batch of chairs."""

import unittest

import torch

from score_guidance.robustness import chair as first
from score_guidance.robustness_extra import CONDITIONS, chair


class ExtraTest(unittest.TestCase):
    def test_reduces_to_the_original_chair(self):
        torch.testing.assert_close(chair("plain", 1, 3), first("familiar", 1, 3))

    def test_shapes_and_changed_parts(self):
        expected = {  # Number of the 12 parts that differ from a plain chair.
            "seat_turned": 4, "short_leg": 1, "skewed_back": 4,
        }
        for name in {c.split("+")[0] for c in CONDITIONS}:
            g = chair(name, 50, 1)
            self.assertEqual(tuple(g.shape), (50, 12, 9))
            self.assertTrue(g.isfinite().all())
            if name in expected:
                diff = (g - chair("plain", 50, 1)).abs().amax(2) > 1e-9
                self.assertTrue((diff.sum(1) == expected[name]).all(), name)


if __name__ == "__main__":
    unittest.main()
