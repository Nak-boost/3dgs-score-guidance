"""Mildly varied chairs with any number of Gaussians, and priors for them (GPU).

A chair is 12 bars. Each bar is drawn with `split` Gaussians, so N = 12 * split.
With split = 1 the plain chair is exactly the one of the original project.
"""

import math

import torch
from torch import nn

from .robustness import chair as base_chair
from .scene import BASIS, UNIT, camera

LAM, STEPS = 100.0, 24
SIGMAS = [0.38 * (0.07 / 0.38) ** (i / (STEPS - 1)) for i in range(STEPS)]
TRAIN_KINDS = ["crooked", "skew_back", "short", "size", "bar_tilt", "splay"]
NEW_KINDS = ["twist_back", "seat_tilt", "lean", "recline"]


def to_bars(g):
    """Endpoints and radius of the bars behind a 12-Gaussian chair."""
    L = torch.einsum("bnk,kij->bnij", g[:, :, 3:], BASIS)
    s, Q = torch.linalg.eigh(L)
    axis, length, r = Q[..., 2], (s[..., 2] / 2).exp() / 0.37, (s[..., 0] / 2).exp()
    flip = axis[..., 0].sign()
    flip[:, :4] = -axis[:, :4, 1].sign()  # Legs run down, posts run up.
    flip[:, 8:10] = axis[:, 8:10, 1].sign()
    half = axis * (flip * length / 2)[..., None]
    return g[:, :, :3] - half, g[:, :, :3] + half, r


def to_gaussians(p, q, r, split):
    at = (torch.arange(split, dtype=torch.float64) + 0.5) / split
    c = p[:, :, None] + (q - p)[:, :, None] * at[:, None]
    length = (q - p).norm(dim=-1)
    u = (q - p) / length[..., None]
    # Shorter pieces overlap a little more, so that a bar has no visible beads.
    long = length / split * (0.37 if split == 1 else 0.5)
    L = 2 * (
        r.log()[..., None, None] * torch.eye(3, dtype=torch.float64)
        + (long / r).log()[..., None, None] * u[..., :, None] * u[..., None, :]
    )
    six = torch.einsum("bnij,kij->bnk", L, BASIS)[:, :, None].expand(-1, -1, split, -1)
    return torch.cat([c, six], -1).flatten(1, 2)


def deform(p, q, kind, rng):
    """Change one aspect of each chair by 30 to 100 percent of a fixed maximum."""
    n = len(p)
    p, q, row = p.clone(), q.clone(), torch.arange(n)
    rand = lambda: torch.rand(n, generator=rng, dtype=torch.float64)  # noqa: E731
    m, sign = 0.3 + 0.7 * rand(), torch.where(rand() < 0.5, -1.0, 1.0).double()
    leg, angle = (4 * rand()).long().clamp_max(3), 2 * math.pi * rand()
    along = (0.48, 0.88)
    if kind == "crooked":
        q[row, leg, 0] += 0.2 * m * angle.cos()
        q[row, leg, 2] += 0.2 * m * angle.sin()
    elif kind == "short":
        q[row, leg] = p[row, leg] + (q - p)[row, leg] * (1 - 0.35 * m)[:, None]
    elif kind == "skew_back":
        q[:, 8:10, 0] += (0.2 * m * sign)[:, None]
        for i, f in enumerate(along):
            for end in (p, q):
                end[:, 10 + i, 0] += 0.2 * m * sign * f
    elif kind == "size":
        scale = 1 + torch.tensor([0.25, 0.2, 0.25]) * (
            2 * torch.rand(n, 3, generator=rng, dtype=torch.float64) - 1
        )
        p, q = p * scale[:, None], q * scale[:, None]
    elif kind == "bar_tilt":
        q[row, 10 + leg % 2, 1] += 0.12 * m * sign
    elif kind == "splay":
        q[:, 0, 0] += 0.15 * m
        q[:, 1, 0] -= 0.15 * m
        q[:, :2, 2] += (0.1 * m)[:, None]
    elif kind == "twist_back":
        turn = math.radians(25) * m * sign
        z0 = p[:, 8, 2]

        def rotate(points, f):
            z = z0 + f * (q0[:, 8, 2] - z0)
            x, d = points[:, 0].clone(), points[:, 2] - z
            c, s = (turn * f).cos(), (turn * f).sin()
            points[:, 0], points[:, 2] = c * x + s * d, z - s * x + c * d

        q0 = q.clone()
        for i in (8, 9):
            rotate(q[:, i], 1.0)
        for i, f in enumerate(along):
            rotate(p[:, 10 + i], f)
            rotate(q[:, 10 + i], f)
    elif kind == "seat_tilt":
        slope = (0.12 * m * sign / 0.39)[:, None]
        q[:, 4:, 1] += slope * q[:, 4:, 0]  # Feet stay on the floor.
        p[:, :, 1] += slope * p[:, :, 0]
    elif kind == "lean":
        slope = (0.2 * m * sign / 0.76)[:, None]
        p[:, :, 0] += slope * (p[:, :, 1] + 0.76)
        q[:, :, 0] += slope * (q[:, :, 1] + 0.76)
    elif kind == "recline":
        q[:, 8:10, 2] -= (0.3 * m)[:, None]
        for i, f in enumerate(along):
            for end in (p, q):
                end[:, 10 + i, 2] -= 0.3 * m * f
    elif kind != "plain":
        raise ValueError(kind)
    return p, q


def chairs(kind, count, seed, split):
    p, q, r = to_bars(base_chair("familiar", count, seed))
    p, q = deform(p, q, kind, torch.Generator().manual_seed(seed + 1))
    return to_gaussians(p, q, r, split)


class Scene:
    """The original renderer for any N and device, in single precision."""

    def __init__(self, mean, device, dtype=torch.float32, size=32):
        kw = dict(device=device, dtype=dtype)
        self.kw, self.mean, self.n = kw, mean.to(**kw), len(mean)
        self.unit, self.basis = UNIT.to(**kw), BASIS.to(**kw)
        axis = (torch.arange(size, **kw) + 0.5) * 2 / size - 1
        y, x = torch.meshgrid(-axis, axis, indexing="ij")
        self.grid = torch.stack([x, y], -1).reshape(-1, 2)

    def params(self, x):
        return self.mean + self.unit * x.reshape(-1, self.n, 9)

    def encode(self, g):
        return ((g.to(**self.kw) - self.mean) / self.unit).flatten(1)

    def render(self, x, views, derivative=False):
        g = self.params(x)
        L = torch.einsum("bnk,kij->bnij", g[:, :, 3:], self.basis)
        s, Q = torch.linalg.eigh(L)
        C = (Q * s.exp().unsqueeze(-2)) @ Q.mT
        if derivative:
            delta = s.unsqueeze(-1) - s.unsqueeze(-2)
            near = delta.abs() < 1e-3
            safe = torch.where(near, torch.ones_like(delta), delta)
            F = s.exp().unsqueeze(-2) * torch.where(
                near, 1 + delta / 2 + delta.square() / 6, safe.expm1() / safe
            )
            U = Q.unsqueeze(2)
            dC = U @ ((U.mT @ self.basis @ U) * F.unsqueeze(2)) @ U.mT
        images, jac = [], []
        for view in views:
            P = camera(*view).to(**self.kw)
            r = self.grid - (g[:, :, :3] @ P.T).unsqueeze(2)
            V = P @ C @ P.T
            a, b, d = V[..., 0, 0], V[..., 0, 1], V[..., 1, 1]
            inv = torch.stack([d, -b, -b, a], -1).unflatten(-1, (2, 2))
            t = r @ (inv / (a * d - b * b)[..., None, None])
            alpha = 0.94 * torch.exp(-0.5 * (t * r).sum(-1))
            trans = (1 - alpha).prod(1)
            images.append(1 - trans)
            if derivative:
                u, v = t.unbind(-1)
                term = torch.stack([0.5 * u * u, u * v, 0.5 * v * v], -1)
                dV = (P @ dC @ P.T).flatten(-2)[..., [0, 1, 3]]
                cols = torch.cat([t @ P, term @ dV.mT], -1)
                weight = trans[:, None] * alpha / (1 - alpha)
                jac.append(
                    (cols * self.unit * weight[..., None]).transpose(1, 2).flatten(2)
                )
        return torch.cat(images, 1), torch.cat(jac, 1) if derivative else None


def linearize(scene, x, views, images):
    img, J = scene.render(x, views, True)
    return J.mT @ J, (J.mT @ (img - images).unsqueeze(-1)).squeeze(-1)


def initialize(scene, start, views, images):
    x = start.expand(len(images), -1).clone()
    eye = torch.eye(x.shape[1], **scene.kw)
    for _ in range(8):
        H, g = linearize(scene, x, views, images)
        x = x - torch.linalg.solve(H + 0.08 * eye, g.unsqueeze(-1)).squeeze(-1)
    return x


@torch.no_grad()
def solve(scene, x, views, images, prior=None, strength=0.35, limit=None):
    """The joint update of the original project, optionally with calibrated trust."""
    eye = torch.eye(x.shape[1], **scene.kw)
    for i, sigma in enumerate(SIGMAS):
        H, g = linearize(scene, x, views, images)
        rhs = -LAM * g
        if prior is not None:
            eps = prior(x, torch.full_like(x[:, :1], sigma))
            d = -strength * sigma * eps
            if limit is not None:
                surprise = eps.square().mean(1, keepdim=True).sqrt()
                d = d * (limit[i] / surprise).clamp_max(1) ** 4
            rhs = rhs + d
        x = x + torch.linalg.solve(eye + LAM * H, rhs.unsqueeze(-1)).squeeze(-1)
    return x


class Mixture(nn.Module):
    """Exact denoiser of one Gaussian per kind of training chair."""

    def __init__(self, groups):
        super().__init__()
        mean, var, basis = [], [], []
        for g in groups:
            g = g.double()
            s, Q = torch.linalg.eigh(torch.cov(g.T))
            mean.append(g.mean(0)), var.append(s.clamp_min(0)), basis.append(Q)
        self.register_buffer("mean", torch.stack(mean).float())
        self.register_buffer("var", torch.stack(var).float())
        self.register_buffer("basis", torch.stack(basis).float())

    @torch.autocast("cuda", enabled=False)
    def forward(self, x, sigma):
        z = torch.einsum("kbd,kde->kbe", x - self.mean[:, None], self.basis)
        var = self.var[:, None] + sigma.square()
        w = (-0.5 * (z.square() / var + var.log()).sum(-1)).softmax(0)
        eps = torch.einsum("kbe,kde->kbd", z / var, self.basis)
        return sigma * (w[..., None] * eps).sum(0)


class MLP(nn.Module):
    def __init__(self, dim, width, depth):
        super().__init__()
        layers, last = [], dim + 1
        for _ in range(depth):
            layers += [nn.Linear(last, width), nn.SiLU()]
            last = width
        self.net = nn.Sequential(*layers, nn.Linear(last, dim))

    def forward(self, x, sigma):
        return self.net(torch.cat([x, sigma.log()], 1))


class Transformer(nn.Module):
    """One token per Gaussian. Weights are shared, so it scales with N."""

    def __init__(self, n, width=192, depth=4, heads=6):
        super().__init__()
        self.n = n
        self.enter = nn.Linear(9, width)
        self.slot = nn.Parameter(torch.randn(n, width) * 0.02)
        self.noise = nn.Sequential(nn.Linear(1, width), nn.SiLU(), nn.Linear(width, width))
        layer = nn.TransformerEncoderLayer(
            width, heads, 4 * width, 0.0, "gelu", batch_first=True, norm_first=True
        )
        self.body = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.leave = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 9))

    def forward(self, x, sigma):
        t = self.enter(x.reshape(-1, self.n, 9)) + self.slot
        t = self.body(t + self.noise(sigma.log())[:, None])
        return self.leave(t).flatten(1)


class Hybrid(nn.Module):
    """A network that only learns what the mixture of Gaussians gets wrong."""

    def __init__(self, mixture, net):
        super().__init__()
        self.mixture, self.net = mixture, net
        nn.init.zeros_(net.leave[1].weight), nn.init.zeros_(net.leave[1].bias)

    def forward(self, x, sigma):
        return self.mixture(x, sigma) + self.net(x, sigma)


def train(model, data, steps, batch=512, lr=1e-3, seed=0):
    """Noise prediction with the same noise range as the original project."""
    model = model.to(data.device).train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    warm = max(1, steps // 20)
    plan = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda i: min(1, (i + 1) / warm) * 0.5 * (1 + math.cos(math.pi * i / steps)),
    )
    rng = torch.Generator(data.device).manual_seed(seed)
    kw, total = dict(generator=rng, device=data.device), 0.0
    for i in range(steps):
        clean = data[torch.randint(len(data), (batch,), **kw)]
        u = torch.rand(batch, 1, **kw)
        sigma = (math.log(0.045) + u * math.log(0.7 / 0.045)).exp()
        eps = torch.randn(clean.shape, **kw)
        # Half precision is used only here; the solver always runs in single.
        with torch.autocast(data.device.type, torch.bfloat16, data.is_cuda):
            pred = model(clean + sigma * eps, sigma)
        loss = (pred.float() - eps).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(), plan.step()
        if i >= steps - 200:
            total += loss.item() / min(steps, 200)
    return model.eval(), total


@torch.no_grad()
def calibrate(prior, clean, quantile=0.99, seed=7):
    rng, out = torch.Generator(clean.device).manual_seed(seed), []
    for sigma in SIGMAS:
        noise = torch.randn(clean.shape, generator=rng, device=clean.device)
        eps = prior(clean + sigma * noise, torch.full_like(clean[:, :1], sigma))
        out.append(eps.square().mean(1).sqrt().quantile(quantile).item())
    return out
