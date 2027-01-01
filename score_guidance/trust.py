"""Follow-up study: which part of the prior helps, and when should it be ignored?

Every method here uses the same observation step, -lam * P * J^T r, and differs
only in how the prior displacement d enters. This isolates the prior.
"""

import math

import torch

from .scene import D, N, UNIT
from .solver import LAMBDA, STEPS, STRENGTH, linearize, project

SIGMAS = [0.38 * (0.07 / 0.38) ** (i / (STEPS - 1)) for i in range(STEPS)]


class NetworkPrior:
    """The denoiser of the original project. Returns the predicted noise."""

    def __init__(self, model):
        self.model = model

    def __call__(self, x, sigma):
        inp = torch.cat([x, x.new_full((len(x), 1), math.log(sigma))], 1)
        return self.model(inp.float()).double()


class GaussianPrior:
    """Exact denoiser of a (mixture of) Gaussian fitted to the clean vectors.

    `groups` is a list of [count, D] tensors, one Gaussian per entry.
    """

    def __init__(self, groups):
        self.mean = torch.stack([g.mean(0) for g in groups])
        self.eig = [torch.linalg.eigh(torch.cov(g.T)) for g in groups]

    def __call__(self, x, sigma):
        eps, logp = [], []
        for mean, (s, Q) in zip(self.mean, self.eig):
            var = s.clamp_min(0) + sigma**2
            z = (x - mean) @ Q
            eps.append(sigma * (z / var) @ Q.T)
            logp.append(-0.5 * (z.square() / var + var.log()).sum(1))
        w = torch.stack(logp).softmax(0)
        return (w[:, :, None] * torch.stack(eps)).sum(0)


def calibrate(prior, clean, quantile=0.99, seed=7):
    """Upper quantile of the RMS noise prediction on familiar, noised shapes."""
    rng = torch.Generator().manual_seed(seed)
    out = []
    with torch.no_grad():
        for sigma in SIGMAS:
            noise = torch.randn(clean.shape, generator=rng, dtype=torch.float64)
            eps = prior(clean + sigma * noise, sigma)
            out.append(eps.square().mean(1).sqrt().quantile(quantile).item())
    return out


@torch.no_grad()
def solve(
    scene, x0, views, images, prior=None, mode="projected",
    strength=STRENGTH, lam=LAMBDA, limit=None, power=None, trace=None,
):
    """mode: none | raw | gaussian | block | projected.

    With `limit` (from `calibrate`), the prior is multiplied by
    min(1, limit / surprise) ** power, a trust between zero and one.
    """
    x = x0.clone()
    for i, sigma in enumerate(SIGMAS):
        H, g = linearize(scene, x, views, images)
        step = project(H, -lam * g, lam)
        if mode != "none":
            eps = prior(x, sigma)
            d = -strength * sigma * eps
            surprise = eps.square().mean(1).sqrt()
            if limit is not None:
                trust = (limit[i] / surprise).clamp_max(1) ** power
                d = d * trust[:, None]
            if trace is not None:
                trace.append(surprise)
            if mode == "raw":
                v = d
            elif mode == "gaussian":
                # One scalar per Gaussian, from its mean squared sensitivity.
                sens = H.diagonal(dim1=1, dim2=2).reshape(-1, N, 9).mean(2)
                v = (d.reshape(-1, N, 9) / (1 + lam * sens)[..., None]).flatten(1)
            elif mode == "block":
                # Directional, but ignores coupling between Gaussians.
                mask = torch.block_diag(*[torch.ones(9, 9, dtype=x.dtype)] * N)
                v = project(H * mask, d, lam)
            elif mode == "projected":
                v = project(H, d, lam)
            else:
                raise ValueError(mode)
            step = step + v
        x = x + step
    assert torch.isfinite(x).all()
    return x


def reorder(scene, x, perm):
    """Relabel the Gaussians, perm being [batch, N]. Rendering is unchanged.

    Slots have different means, so this must act on the physical parameters.
    """
    g = scene.params(x)
    return scene.encode(g.gather(1, perm[:, :, None].expand_as(g)))


def shuffle_slots(scene, x, seed):
    rng = torch.Generator().manual_seed(seed)
    return reorder(scene, x, torch.stack([torch.randperm(N, generator=rng) for _ in x]))


def assign(cost):
    """Hungarian algorithm. Column chosen for each row of a square cost list."""
    n, inf = len(cost), float("inf")
    u, v, match = [0.0] * (n + 1), [0.0] * (n + 1), [0] * (n + 1)
    for i in range(1, n + 1):
        match[0], j0 = i, 0
        least, used, way = [inf] * (n + 1), [False] * (n + 1), [0] * (n + 1)
        while match[j0]:
            used[j0] = True
            row, delta, j1 = match[j0], inf, 0
            for j in range(1, n + 1):
                if not used[j]:
                    cur = cost[row - 1][j - 1] - u[row] - v[j]
                    if cur < least[j]:
                        least[j], way[j] = cur, j0
                    if least[j] < delta:
                        delta, j1 = least[j], j
            for j in range(n + 1):
                if used[j]:
                    u[match[j]] += delta
                    v[j] -= delta
                else:
                    least[j] -= delta
            j0 = j1
        while j0:
            match[j0] = match[way[j0]]
            j0 = way[j0]
    columns = [0] * n
    for j in range(1, n + 1):
        columns[match[j] - 1] = j - 1
    return columns


def align_slots(scene, x, templates):
    """Relabel each object to agree with its closest training template."""
    g, t = scene.params(x) / UNIT, scene.params(templates) / UNIT
    perms = []
    for obj in g:
        options = []
        for template in t:
            cost = torch.cdist(template, obj).square()
            cols = assign(cost.tolist())
            options.append((cost[range(N), cols].sum().item(), cols))
        perms.append(min(options)[1])
    return reorder(scene, x, torch.tensor(perms))


assert D == N * 9
