"""Procedural aircraft and three-storey pavilions at four Gaussian budgets."""

import math

import torch
from bike import bikes

from score_guidance.scene import BASIS

BUDGETS = (12, 48, 96, 192)


class Parts:
    def __init__(self, batch, seed):
        self.rng = torch.Generator().manual_seed(seed)
        self.zero = torch.zeros(batch, dtype=torch.float64)
        self.parts = []

    def rnd(self, mid, spread):
        return mid + spread * (
            2 * torch.rand(self.zero.shape, dtype=torch.float64, generator=self.rng) - 1
        )

    def xyz(self, v):
        return torch.stack([q + self.zero for q in v], -1)

    def ell(self, center, scales):
        self.parts.append(
            torch.cat(
                [self.xyz(center), 2 * self.xyz(scales).log(), self.xyz((0, 0, 0))], -1
            )
        )

    def rod(self, a, b, w, f=0.45):
        a, b = self.xyz(a), self.xyz(b)
        v = b - a
        length = v.norm(dim=-1)
        u = v / length[:, None]
        lw = (w + self.zero).log()
        L = 2 * (
            lw[:, None, None] * torch.eye(3)
            + ((length * f).log() - lw)[:, None, None] * u[:, :, None] * u[:, None, :]
        )
        self.parts.append(
            torch.cat([(a + b) / 2, torch.einsum("bij,kij->bk", L, BASIS)], -1)
        )

    def finish(self, n):
        assert len(self.parts) == n, (n, len(self.parts))
        g = torch.stack(self.parts, 1)
        assert torch.isfinite(g).all()
        return g


def planes(n, batch, seed):
    """Swept wings, winglets, twin nacelles, pylon mounts and tail surfaces."""
    p = Parts(batch, seed)
    half = p.rnd(0.795, 0.048)
    span = p.rnd(0.776, 0.057)
    sweep = p.rnd(0.33, 0.05)
    height = p.rnd(0.28, 0.041)
    eng = p.rnd(0.305, 0.027)
    chord = p.rnd(0.293, 0.023)
    thick = p.rnd(0.068, 0.006)
    # fuselage + fin + 2*(wing + tailplane + engine) = budget
    body, fin, wing, tail, pod = {
        12: (4, 2, 1, 1, 1),
        48: (10, 4, 9, 4, 4),
        96: (18, 8, 18, 7, 10),
        192: (36, 14, 36, 14, 21),
    }[n]
    for k in range(body):
        u = 2 * (k + 0.5) / body - 1
        taper = min(1, ((1 - u) / 0.29) ** 0.52, ((1 + u) / 0.57) ** 0.68)
        r = thick * taper
        p.ell(
            (u * half, 0.065 * max(0, (-u - 0.5) * 2) ** 2, 0),
            (half * 1.05 / body, r, r * 0.96),
        )
    for k in range(fin):
        t = (k + 0.5) / fin
        p.ell(
            ((-0.677 - 0.259 * t) * half, 0.025 + height * t, 0),
            (0.091 - 0.062 * t, 0.58 * height / fin, 0.012),
        )
    for sign in [-1, 1]:
        m = wing - int(wing > 1)
        for k in range(m):
            t = (k + 0.5) / m
            x = 0.075 - sweep * t
            p.ell(
                (x, -0.024 + 0.079 * t, sign * span * t),
                (0.43 * chord * (1 - 0.75 * t), 0.025 - 0.013 * t, 0.55 * span / m),
            )
        if wing > 1:
            x = 0.075 - sweep
            p.rod(
                (x, 0.055, sign * span),
                (x - 0.025, 0.134, sign * (span + 0.018)),
                0.014,
            )
        for k in range(tail):
            t = (k + 0.5) / tail
            p.ell(
                (
                    (-0.699 - 0.175 * t) * half,
                    0.051 + 0.026 * t,
                    sign * 0.36 * span * t,
                ),
                (0.073 - 0.041 * t, 0.014, 0.20 * span / tail),
            )
        x = 0.138 - sweep * 0.28
        y = -0.112
        if pod == 1:
            p.ell((x, y, sign * eng), (0.098, 0.054, 0.054))
        else:
            p.rod((x - 0.024, y, sign * eng), (x - 0.07, 0.01, sign * eng), 0.017)
            shells = {4: 3, 10: 3, 21: 8}[pod]
            for k in range(shells):
                t = (k + 0.5) / shells
                p.ell(
                    (x + 0.19 * (t - 0.5), y, sign * eng),
                    (0.102 / shells, 0.049 * t**0.2, 0.049 * t**0.2),
                )
            rim = pod - shells - 1
            for k in range(rim):

                def ring(j):
                    t = math.tau * j / rim
                    return (
                        x + 0.105,
                        y + 0.054 * math.cos(t),
                        sign * eng + 0.054 * math.sin(t),
                    )

                p.rod(ring(k), ring(k + 1), 0.010)
    return p.finish(n)


def buildings(n, batch, seed):
    """Three levels of timber columns, layered upturned eaves and balcony rails."""
    p = Parts(batch, seed)
    width = p.rnd(0.55, 0.045)
    depth = p.rnd(0.82, 0.09)
    pitch = p.rnd(0.422, 0.029)
    rise = p.rnd(0.16, 0.024)
    taper = p.rnd(0.137, 0.019)
    lift = p.rnd(0.073, 0.013)
    for level in range(3):
        w = width * (1 - level * taper)
        d = w * depth
        floor = -0.665 + pitch * level
        top = floor + pitch * 0.714
        # Each level carries 4 / 16 / 32 / 64 ordered splats.
        if n == 12:
            for side in [-1, 1]:
                p.rod((side * w * 0.61, floor, 0), (side * w * 0.61, top, 0), 0.062)
                p.rod((side * w, top, 0), (0, top + rise, 0), 0.085)
            continue
        for sx in [-1, 1]:
            for sz in [-1, 1]:
                p.rod(
                    (sx * 0.65 * w, floor, sz * 0.65 * d),
                    (sx * 0.65 * w, top, sz * 0.65 * d),
                    0.022,
                )
                p.rod((sx * w, top + lift, sz * d), (0, top + rise, 0), 0.025)
        for side in [-1, 1]:
            p.rod(
                (-w * 0.78, floor, side * d * 0.78),
                (w * 0.78, floor, side * d * 0.78),
                0.029,
            )
            p.rod(
                (side * w * 0.78, floor, -d * 0.78),
                (side * w * 0.78, floor, d * 0.78),
                0.029,
            )
            p.rod((-w, top, side * d), (w, top, side * d), 0.025)
            p.rod((side * w, top, -d), (side * w, top, d), 0.025)
        if n >= 96:
            for side in [-1, 1]:
                for f in [-0.5, 0.5]:
                    p.rod((f * w, top, side * d), (0, top + rise, 0), 0.023)
                    p.rod((side * w, top, f * d), (0, top + rise, 0), 0.023)
                p.rod(
                    (-w * 0.76, floor + 0.094, side * d * 0.76),
                    (w * 0.76, floor + 0.094, side * d * 0.76),
                    0.012,
                )
                p.rod(
                    (side * w * 0.76, floor + 0.094, -d * 0.76),
                    (side * w * 0.76, floor + 0.094, d * 0.76),
                    0.012,
                )
                p.rod((side * w * 0.3, floor, 0), (side * w * 0.3, top, 0), 0.018)
                p.rod((0, floor, side * d * 0.3), (0, top, side * d * 0.3), 0.018)
        if n == 192:
            for side in [-1, 1]:
                for f in [-0.75, 0, 0.75]:
                    p.rod((f * w, top, side * d), (0, top + rise, 0), 0.021)
                    p.rod((side * w, top, f * d), (0, top + rise, 0), 0.021)
                for f in [-0.72, -0.36, 0, 0.36, 0.72]:
                    p.rod(
                        (f * w, floor, side * d * 0.76),
                        (f * w, floor + 0.10, side * d * 0.76),
                        0.009,
                    )
                    p.rod(
                        (side * w * 0.76, floor, f * d),
                        (side * w * 0.76, floor + 0.10, f * d),
                        0.009,
                    )
    return p.finish(n)


SHAPES = {"bicycle": bikes, "airplane": planes, "building": buildings}
