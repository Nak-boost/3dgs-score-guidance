"""Orthographic, constant-colour anisotropic 3D splats. All lengths in scene units."""

import math

import torch

N = 12
D = N * 9
SIZE = 32
SEEN = [(26, 13), (-8, 12)]
HELD = [(-58, 20), (84, 7), (135, 28), (-105, -8)]
# Frobenius-orthonormal basis of symmetric matrices.
BASIS = torch.zeros(6, 3, 3, dtype=torch.float64)
for i, (a, b) in enumerate([(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]):
    BASIS[i, a, b] = BASIS[i, b, a] = 1 if a == b else 2**-0.5
UNIT = torch.tensor([0.11] * 3 + [0.48] * 6, dtype=torch.float64)


def chairs(count, seed):
    """Shared slots: four legs, four seat slats, two posts, two crossbars."""
    rng = torch.Generator().manual_seed(seed)

    def rand():
        return 2 * torch.rand(count, generator=rng, dtype=torch.float64) - 1

    w = 0.39 + 0.095 * rand()
    depth = w * (0.94 + 0.09 * rand())
    y = -0.095 + 0.055 * rand()
    h = 0.60 + 0.115 * rand()
    tilt = 0.09 + 0.08 * rand()
    flare = 0.10 + 0.08 * rand()
    radius = 0.046 + 0.009 * rand()
    one = torch.ones_like(y)
    parts = []

    def bar(start, end, thick):
        p, q = [torch.stack([one * t for t in xyz], -1) for xyz in (start, end)]
        length = (q - p).norm(dim=1)
        u = (q - p) / length[:, None]
        # log covariance of an ellipsoid with principal axis u.
        L = 2 * (
            thick.log()[:, None, None] * torch.eye(3)
            + (length * 0.37 / thick).log()[:, None, None]
            * u[:, :, None]
            * u[:, None, :]
        )
        parts.append(torch.cat([(p + q) / 2, torch.einsum("bij,kij->bk", L, BASIS)], 1))

    for sx, sz in [(1, 1), (-1, 1), (1, -1), (-1, -1)]:
        bar(
            (sx * w * 0.81, y, sz * depth * 0.80),
            (sx * w * (0.81 + flare), -0.76, sz * depth * (0.80 + flare)),
            radius,
        )
    for i in range(4):
        z = (i - 1.5) * depth * 0.48
        bar((-1.13 * w, y, z), (1.13 * w, y, z), depth * 0.245)
    for sx in [-1, 1]:
        bar(
            (sx * w * 0.81, y, -depth * 0.8),
            (sx * w * 0.81, y + h, -depth * 0.8 - tilt),
            radius,
        )
    for frac in [0.48, 0.88]:
        z = -depth * 0.8 - tilt * frac
        bar((-w * 0.87, y + h * frac, z), (w * 0.87, y + h * frac, z), radius * 1.44)
    return torch.stack(parts, 1)


def camera(az, el):
    a, e = math.radians(az), math.radians(el)
    c, s = math.cos(a), math.sin(a)
    return torch.tensor(
        [[c, 0, s], [s * math.sin(e), math.cos(e), -c * math.sin(e)]],
        dtype=torch.float64,
    )


class Scene:
    def __init__(self, mean, size=SIZE):
        self.mean = mean
        axis = (torch.arange(size, dtype=torch.float64) + 0.5) * 2 / size - 1
        y, x = torch.meshgrid(-axis, axis, indexing="ij")
        self.grid = torch.stack([x, y], -1).reshape(-1, 2)

    def params(self, x):
        return self.mean + UNIT * x.reshape(-1, N, 9)

    def encode(self, g):
        return ((g - self.mean) / UNIT).flatten(1)

    def render(self, x, views, derivative=False):
        """Return images [batch, pixels] and optionally d(image)/d(normalized x)."""
        g = self.params(x)
        L = torch.einsum("bnk,kij->bnij", g[:, :, 3:], BASIS)
        s, Q = torch.linalg.eigh(L)
        C = (Q * s.exp().unsqueeze(-2)) @ Q.mT
        if derivative:
            # Frechet derivative of exp(L), including repeated eigenvalues.
            delta = s.unsqueeze(-1) - s.unsqueeze(-2)
            F = s.exp().unsqueeze(-2) * torch.where(
                delta.abs() < 1e-8, 1 + delta / 2, delta.expm1() / delta
            )
            U = Q.unsqueeze(2)
            dC = U @ ((U.mT @ BASIS @ U) * F.unsqueeze(2)) @ U.mT
        images, jac = [], []
        for view in views:
            P = camera(*view)
            r = self.grid - (g[:, :, :3] @ P.T).unsqueeze(2)
            V = P @ C @ P.T
            t = r @ torch.linalg.inv(V)
            alpha = 0.94 * torch.exp(-0.5 * (t * r).sum(-1))
            trans = (1 - alpha).prod(1)
            images.append(1 - trans)
            if derivative:
                # d alpha = alpha * [t^T d mu + 0.5 t^T dV t].
                u, v = t.unbind(-1)
                term = torch.stack([0.5 * u * u, u * v, 0.5 * v * v], -1)
                dV = (P @ dC @ P.T).flatten(-2)[..., [0, 1, 3]]
                cols = torch.cat([t @ P, term @ dV.mT], -1)
                weight = trans[:, None] * alpha / (1 - alpha)
                jac.append((cols * UNIT * weight[..., None]).transpose(1, 2).flatten(2))
        return torch.cat(images, 1), torch.cat(jac, 1) if derivative else None
