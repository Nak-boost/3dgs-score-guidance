"""Small CPU test of score guidance in the geometry parameters of 3D Gaussians."""

import math

import torch
from torch import nn

from .scene import D

STEPS = 24
LAMBDA = 100.0
STRENGTH = 0.18


def network():
    return nn.Sequential(
        nn.Linear(D + 1, 192),
        nn.SiLU(),
        nn.Linear(192, 192),
        nn.SiLU(),
        nn.Linear(192, D),
    )


def train(x, seed, *, losses=None):
    torch.manual_seed(seed)
    model = network()
    opt = torch.optim.AdamW(model.parameters(), lr=0.002)
    for i in range(1600):
        clean = x[torch.randint(len(x), (96,))].float()
        log_s = torch.empty(96, 1).uniform_(math.log(0.045), math.log(0.7))
        eps = torch.randn_like(clean)
        pred = model(torch.cat([clean + eps * log_s.exp(), log_s], 1))
        loss = (pred - eps).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if losses is not None:
            losses.append(loss.item())
    print("seed", seed, "last eps loss", round(loss.item(), 5))
    return model.eval()


def project(H, d, lam=LAMBDA):
    """Solve (Id + lam J^T J) v = d without forming the inverse."""
    return torch.linalg.solve(torch.eye(D) + lam * H, d.unsqueeze(-1)).squeeze(-1)


def linearize(scene, x, views, images):
    img, J = scene.render(x, views, True)
    return J.mT @ J, (J.mT @ (img - images).unsqueeze(-1)).squeeze(-1)


@torch.no_grad()
def solve(scene, x0, views, images, model, mode, lam=LAMBDA):
    x = x0.clone()
    for i in range(STEPS):
        H, g = linearize(scene, x, views, images)
        if mode == "residual_only":
            x = x + project(H, -lam * g, lam)
            continue
        lr = 1.5 / H.abs().sum(-1).amax(-1, keepdim=True).clamp_min(0.01)
        if mode == "observed":
            x = x - lr * g
            continue
        sigma = 0.38 * (0.07 / 0.38) ** (i / (STEPS - 1))
        inp = torch.cat([x, x.new_full((len(x), 1), math.log(sigma))], dim=1)
        # sigma^2 times the VE score -epsilon/sigma = denoising displacement.
        d = -sigma * model(inp.float()).double()
        if mode == "residual":
            # Joint step: argmin ||v - STRENGTH*d||^2 + lam ||r + Jv||^2.
            # J^T r enters once, replacing the separate observation update.
            x = x + project(H, STRENGTH * d - lam * g, lam)
            continue
        if mode not in ("raw", "projected"):
            raise ValueError(mode)
        v = d if mode == "raw" else project(H, d, lam)
        x = x - lr * g + STRENGTH * v
    assert torch.isfinite(x).all()
    return x
