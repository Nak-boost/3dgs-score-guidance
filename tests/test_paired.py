"""Cross-check fast scoring, likelihood gradients and both prior/solver branches."""

import sys
import unittest
from pathlib import Path

import torch
from score_guidance.scene import SEEN, Scene

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
try:
    import paired_run as study
finally:
    sys.path.pop(0)


class PairedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_render_and_gradient(self):
        self.addCleanup(study.dimensions, 12)
        for n in study.BUDGETS:
            study.dimensions(n)
            g = study.SHAPES["bicycle"](n, 2, 12)
            sc = Scene(g.mean(0), 24)
            x = sc.encode(g)
            ref = sc.render(x, SEEN)[0]
            torch.testing.assert_close(
                study.render(g, SEEN, 24).flatten(1), ref, atol=1e-10, rtol=1e-10
            )
            a, grad = study.compact.compact(
                sc, x, SEEN, ref.flip(0), gradient_only=True
            )
            self.assertIsNone(a)
            _, J = sc.render(x, SEEN, True)
            exact = (J.mT @ (ref - ref.flip(0)).unsqueeze(-1)).squeeze(-1)
            torch.testing.assert_close(grad, exact, atol=1e-10, rtol=1e-10)

    def test_analytic_score(self):
        data = torch.tensor([[1.0, 1.0], [-1.0, -1.0]], dtype=torch.float64)
        inp = torch.tensor([[0.2, 0.6, -2.0], [0.5, 0.15, -1.0]], dtype=torch.float64)
        sigma = inp[:, 2].exp()
        expected = torch.linalg.solve(
            data.T @ data / len(data) + sigma[:, None, None] ** 2 * torch.eye(2),
            (inp[:, :2] * sigma[:, None]).unsqueeze(-1),
        )
        torch.testing.assert_close(study.GaussianScore(data)(inp), expected.squeeze(-1))

    def test_adam_matches_torch(self):
        g = study.SHAPES["airplane"](12, 2, 122)
        sc = Scene(g.mean(0), study.SIZE)
        obs = study.render(g, SEEN, study.SIZE)
        x = torch.zeros(2, 108, dtype=torch.float64, requires_grad=True)
        opt = torch.optim.Adam([x], lr=0.03)
        for _, pred, _ in study.solve(sc, SEEN, obs, "adam", 0.03, steps=(1, 2, 3)):
            img, J = sc.render(x.detach(), SEEN, True)
            grad = (J.mT @ (img - obs.flatten(1)).unsqueeze(-1)).squeeze(-1)
            x.grad = grad * (32 / study.SIZE) ** 2
            opt.step()
            torch.testing.assert_close(
                sc.params(x.detach()), pred, rtol=1e-9, atol=1e-9
            )


if __name__ == "__main__":
    unittest.main()
