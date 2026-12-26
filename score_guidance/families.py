"""Five procedural object families in the same 12-slot Gaussian representation."""

import torch

from .scene import BASIS, N, chairs

TRAIN = ("chair", "table", "shelf")
UNSEEN = ("bench", "ladder")


def objects(name, count, seed):
    if name == "chair":
        return chairs(count, seed)
    rng = torch.Generator().manual_seed(seed)

    def rnd(center, spread):
        return center + spread * (
            2 * torch.rand(count, generator=rng, dtype=torch.float64) - 1
        )

    parts = []

    def bar(p, q, radius):
        a, b = [
            torch.stack([torch.as_tensor(x).expand(count) for x in xyz], -1).double()
            for xyz in (p, q)
        ]
        length = (b - a).norm(dim=1)
        u = (b - a) / length[:, None]
        logcov = 2 * (
            radius.log()[:, None, None] * torch.eye(3)
            + (length * 0.37 / radius).log()[:, None, None]
            * u[:, :, None]
            * u[:, None, :]
        )
        parts.append(
            torch.cat([(a + b) / 2, torch.einsum("bij,kij->bk", logcov, BASIS)], 1)
        )

    r = rnd(0.045, 0.008)
    if name in ("table", "bench"):
        bench = name == "bench"
        w = rnd(0.65, 0.055) if bench else rnd(0.50, 0.08)
        z = rnd(0.275, 0.04) if bench else rnd(0.405, 0.065)
        top = rnd(-0.165, 0.055) if bench else rnd(0.215, 0.09)
        spread = rnd(0.07, 0.05)
        for sx, sz in [(1, 1), (-1, 1), (1, -1), (-1, -1)]:
            bar(
                (sx * w * 0.81, top, sz * z * 0.8),
                (sx * w * (0.81 + spread), -0.76, sz * z * (0.8 + spread)),
                r,
            )
        for i in range(4):
            at = (i - 1.5) * z * 0.48
            bar((-w * 1.10, top, at), (w * 1.10, top, at), z * 0.245)
        if bench:
            # Low back with a wide seat, absent from the source pool.
            h = rnd(0.38, 0.07)
            for sx in [-1, 1]:
                bar(
                    (sx * w * 0.81, top, -z * 0.8),
                    (sx * w * 0.81, top + h, -z * 1.1),
                    r,
                )
            for f in (0.40, 0.86):
                bar(
                    (-0.9 * w, top + f * h, -z * (0.8 + 0.3 * f)),
                    (0.9 * w, top + f * h, -z * (0.8 + 0.3 * f)),
                    r * 1.2,
                )
        else:
            for s in (-1, 1):
                bar(
                    (s * w * 0.81, top - 0.14, -0.80 * z),
                    (s * w * 0.81, top - 0.14, 0.80 * z),
                    r,
                )
            for s in (-1, 1):
                bar(
                    (-0.81 * w, top - 0.14, s * z * 0.80),
                    (0.81 * w, top - 0.14, s * z * 0.80),
                    r,
                )
    elif name == "shelf":
        w, z, h = rnd(0.46, 0.085), rnd(0.25, 0.055), rnd(0.69, 0.075)
        for sx, sz in [(1, 1), (-1, 1), (1, -1), (-1, -1)]:
            bar((sx * w, h, sz * z), (sx * w, -h, sz * z), r)
        for f in [-0.90, -0.30, 0.30, 0.90]:
            for s in (-1, 1):
                bar((-w, f * h, s * z * 0.63), (w, f * h, s * z * 0.63), r * 1.3)
    elif name == "ladder":
        w, h, lean = rnd(0.31, 0.055), rnd(0.73, 0.06), rnd(0.22, 0.07)
        for s in (1, -1):
            bar((s * w, -h, lean), (s * w, h, -lean), r)
        for i in range(10):
            f = (i - 4.5) * 0.19
            bar((-w, h * f, -lean * f), (w, h * f, -lean * f), r * 0.7)
    else:
        raise ValueError(name)
    assert len(parts) == N
    return torch.stack(parts, 1)
