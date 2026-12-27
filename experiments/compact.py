"""Exact normal equations via 5 projected parameters per splat per camera.
Avoid materializing a 108-column Jacobian per pixel at high resolutions.
All reductions stay in float64. The render, model and loss are unchanged.
"""

import torch

from score_guidance import experiment, solver
from score_guidance.scene import BASIS, UNIT, D, N, camera


def compact(scene, x, views, images, *, gradient_only=False):
    b = len(x)
    g = scene.params(x)
    L = torch.einsum("bnk,kij->bnij", g[:, :, 3:], BASIS)
    s, Q = torch.linalg.eigh(L)
    C = (Q * s.exp().unsqueeze(-2)) @ Q.mT
    delta = s.unsqueeze(-1) - s.unsqueeze(-2)
    F = s.exp().unsqueeze(-2) * torch.where(
        delta.abs() < 1e-8, 1 + delta / 2, delta.expm1() / delta
    )
    U = Q.unsqueeze(2)
    dC = U @ ((U.mT @ BASIS @ U) * F.unsqueeze(2)) @ U.mT
    H = None if gradient_only else x.new_zeros(b, D, D)
    grad = x.new_zeros(b, D, 1)
    pixels = len(scene.grid)
    grid = scene.grid.mT.contiguous()
    for k, v in enumerate(views):
        P = camera(*v)
        mu = g[:, :, :3] @ P.T
        A = torch.linalg.inv(P @ C @ P.T)
        # Keep the block diagonal map sparse, especially for 192 splats.
        T = x.new_zeros(b, N, 5, 9)
        T[:, :, :2, :3] = P * UNIT[:3]
        cov = (P @ dC @ P.T).flatten(-2)[..., [0, 1, 3]].mT * UNIT[3:]
        T[:, :, 2:, 3:] = cov
        # Work on a small block of objects at a time.
        for lo in range(0, b, max(1, 8192 // pixels)):
            sl = slice(lo, lo + max(1, 8192 // pixels))
            xy = grid - mu[sl, :, :, None]
            uv = A[sl] @ xy
            u, w = uv.unbind(2)
            dx, dy = xy.unbind(2)
            a = torch.addcmul(dx * u, dy, w).mul_(-0.5).exp_().mul_(0.94)
            inv = 1 - a
            trans = inv.prod(1)
            weight = trans[:, None] * a / inv
            fx, fy = weight * u, weight * w
            J = torch.stack((fx, fy, 0.5 * fx * u, fx * w, 0.5 * fy * w), 2).flatten(
                1, 2
            )
            diff = 1 - trans - images[sl, k * pixels : (k + 1) * pixels]
            if not gradient_only:
                right = (J @ J.mT).reshape(-1, 5 * N, N, 5).transpose(1, 2) @ T[sl]
                left = T[sl].mT @ right.transpose(1, 2).reshape(-1, N, 5, D)
                H[sl] += left.reshape(-1, D, D)
            grad[sl] += (
                T[sl].mT @ (J @ diff.unsqueeze(-1)).reshape(-1, N, 5, 1)
            ).reshape(-1, D, 1)
    return H, grad.squeeze(-1)


def enable(scale=1.0):
    def normalized(scene, x, views, images):
        H, g = compact(scene, x, views, images)
        return H * scale, g * scale

    solver.linearize = experiment.linearize = normalized


def verify():
    from time import perf_counter

    from score_guidance.families import objects
    from score_guidance.scene import SEEN, Scene

    torch.set_num_threads(1)
    rows = []
    for size in (32, 64, 128):
        truth = objects("chair", 4, 2791)
        sc = Scene(truth.mean(0), size)
        x = sc.encode(truth)
        y = sc.render(x.flip(0), SEEN)[0]
        t = perf_counter()
        H, g = solver.linearize(sc, x, SEEN, y)
        t1 = perf_counter()
        h, d = compact(sc, x, SEEN, y)
        t2 = perf_counter()
        torch.testing.assert_close(h, H, atol=1e-10, rtol=1e-10)
        torch.testing.assert_close(d, g, atol=1e-10, rtol=1e-10)
        rows.append(
            dict(
                size=size,
                H_error=float((h - H).abs().max()),
                gradient_error=float((d - g).abs().max()),
                original_s=t1 - t,
                compact_s=t2 - t1,
            )
        )
    return rows


if __name__ == "__main__":
    print(verify())
