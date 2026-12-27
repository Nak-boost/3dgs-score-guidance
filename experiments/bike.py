"""Controlled two-view pilot. One renderer, three independently trained bicycle priors."""

import csv
import math
import time
from pathlib import Path

import compact
import torch

from score_guidance import scene
from score_guidance import solver as s
from score_guidance.scene import BASIS, HELD, SEEN, Scene

COUNTS = [12, 48, 96]
SIZE = 80
EVAL = 192
TEST = 3


def bikes(n, batch, seed):
    rng = torch.Generator().manual_seed(seed)

    def rnd(mid, spread):
        return mid + spread * (
            2 * torch.rand(batch, dtype=torch.float64, generator=rng) - 1
        )

    r = rnd(0.302, 0.023)
    a = rnd(0.526, 0.045)
    h = rnd(0.286, 0.047)
    y = rnd(-0.195, 0.016)
    x = rnd(-0.18, 0.044)
    reach = rnd(0.32, 0.05)
    wide = rnd(0.246, 0.035)
    tilt = rnd(0, 0.16)
    parts = []

    def xyz(v):
        return torch.stack([q + 0 * r for q in v], -1)

    def bar(p, q, width, span=0.46):
        p, q = xyz(p), xyz(q)
        d = q - p
        length = d.norm(dim=-1)
        u = d / length[:, None]
        logw = (width + 0 * r).log()
        L = 2 * (
            logw[:, None, None] * torch.eye(3)
            + ((length * span).log() - logw)[:, None, None]
            * u[:, :, None]
            * u[:, None, :]
        )
        parts.append(torch.cat([(p + q) / 2, torch.einsum("bij,kij->bk", L, BASIS)], 1))

    segments, spokes = {12: (4, 0), 48: (12, 4), 96: (24, 12), 192: (48, 24)}[n]
    for sign in (-1, 1):
        for k in range(segments):
            t = 2 * math.pi * k / segments
            c = math.cos(t)
            f = math.sin(t)
            radius = r * (0.84 if n == 12 else 0.98 if n == 48 else 1.0)
            dx, dz = -r * f * math.pi / segments, r * c * math.pi / segments
            bar(
                (sign * a + radius * c - dx, y + radius * f - dz, 0),
                (sign * a + radius * c + dx, y + radius * f + dz, 0),
                {12: 0.046, 48: 0.020, 96: 0.017, 192: 0.016}[n],
                0.50,
            )
        for k in range(spokes):
            t = 2 * math.pi * k / spokes + tilt
            bar(
                (sign * a, y, (-1) ** k * 0.033),
                (sign * a + r * t.cos(), y + r * t.sin(), 0),
                0.005 if n == 192 else 0.0068,
                0.40,
            )
    back = (-a, y, 0)
    front = (a, y, 0)
    seat = (x, h, 0)
    head = (reach, h + 0.035, 0)
    crank = (-0.055, y - 0.028, 0)
    bar(back, seat, 0.021)
    bar(seat, head, 0.023)
    bar(head, front, 0.022)
    bar(head, crank, 0.024)
    if n >= 48:
        bar(crank, seat, 0.021)
        bar(back, crank, 0.014)
        bar(seat, (x - 0.042, h + 0.145, 0), 0.013)
        bar((x - 0.165, h + 0.157, 0), (x + 0.072, h + 0.157, 0), 0.028)
        bar(head, (reach - 0.047, h + 0.204, 0), 0.015)
        bar((reach - 0.047, h + 0.204, 0), (reach + 0.074, h + 0.238, 0), 0.015)
        bar((reach + 0.074, h + 0.238, -wide), (reach + 0.074, h + 0.238, wide), 0.014)
        for side in [-1, 1]:
            bar(
                (reach + 0.074, h + 0.238, side * wide),
                (reach - 0.035, h + 0.244, side * wide),
                0.019,
            )
            bar((side * a, y, -0.063), (side * a, y, 0.063), 0.022)
        bar((-0.055, y - 0.028, -0.077), (-0.055, y - 0.028, 0.077), 0.048)
    if n >= 96:
        for side in [-1, 1]:
            bar((side * a, y, side * 0.045), seat if side == -1 else head, 0.010)
            bar(
                (-0.055, y - 0.028, 0.072 * side),
                (-0.055 + 0.075 * side, y - 0.028 + 0.097 * side, 0.072 * side),
                0.011,
            )
            bar(
                (-0.055 + 0.075 * side, y - 0.028 + 0.097 * side, 0.072 * side),
                (-0.055 + 0.075 * side, y - 0.028 + 0.097 * side, 0.166 * side),
                0.016,
            )
            bar(
                (-a, y + 0.028 * side, 0.054),
                (-0.055, y - 0.028 + 0.055 * side, 0.054),
                0.006,
            )
    if n == 192:
        # The chainring and two hub flanges add 24 curved detail segments.
        for cx, cy, cz, rad, num in [
            (-0.055, y - 0.028, 0.054, 0.071, 12),
            (-a, y, 0.045, 0.036, 6),
            (a, y, -0.045, 0.036, 6),
        ]:
            for k in range(num):

                def point(j):
                    t = math.tau * j / num
                    return (cx + rad * math.cos(t), cy + rad * math.sin(t), cz)

                bar(point(k), point(k + 1), 0.008)
    assert len(parts) == n
    return torch.stack(parts, 1)


def cholesky_step(H, d, lam):
    """Solve the symmetric positive definite system without batched LU pivots."""
    A = torch.eye(H.shape[-1], dtype=H.dtype, device=H.device) + lam * (H + H.mT) * 0.5
    step = torch.cholesky_solve(d.unsqueeze(-1), torch.linalg.cholesky(A))
    torch.testing.assert_close(A @ step, d.unsqueeze(-1), rtol=1e-8, atol=1e-9)
    return step.squeeze(-1)


def config(n):
    s.project = cholesky_step
    scene.N = compact.N = n
    s.D = scene.D = compact.D = n * 9
    compact.enable((32 / SIZE) ** 2)


@torch.no_grad()
def render(g, cams, size):
    config(g.shape[1])
    sc = Scene(g[0], size)
    return torch.stack(
        [
            torch.stack(
                [
                    sc.render(sc.encode(z[None]), [cam])[0].view(size, size)
                    for cam in cams
                ]
            )
            for z in g
        ]
    )


def main():
    torch.set_num_threads(3)
    dest = Path("results")
    dest.mkdir(exist_ok=True)
    gt = bikes(96, TEST, 67100)
    images = render(gt, SEEN, SIZE)
    target = render(gt, HELD, EVAL)
    torch.save(
        dict(gt=gt, inputs=images, held=target, seen=SEEN, cameras=HELD),
        dest / "inputs.pt",
    )
    rows = []
    for n in COUNTS:
        t = time.perf_counter()
        config(n)
        p = dest / f"n{n}"
        p.mkdir(exist_ok=True)
        data = bikes(n, 512, 4388)
        sc = Scene(data.mean(0), SIZE)
        z = sc.encode(data)
        m = s.train(z, 0)
        torch.save(m.state_dict(), p / "model.pt")
        torch.save(data, p / "train.pt")
        train_time = time.perf_counter() - t
        print(n, "trained", train_time, flush=True)
        y = images.flatten(1)
        x = z.new_zeros(TEST, n * 9)
        init = sc.params(x)
        for _ in range(4):
            H, g = s.linearize(sc, x, SEEN, y)
            x += s.project(H, -g, 1.0)
        warm = sc.params(x)
        pred = sc.params(s.solve(sc, x, SEEN, y, m, "residual", lam=10.0))
        pred_time = time.perf_counter() - t - train_time
        actual = render(pred, HELD, EVAL)
        observed = render(pred, SEEN, SIZE)
        mse = (actual - target).square().mean((1, 2, 3)) * 1000
        fit = (observed - images).square().mean((1, 2, 3)) * 1000
        assert torch.isfinite(mse).all()
        torch.save(
            dict(
                mean=sc.mean,
                initial=init,
                warm=warm,
                pred=pred,
                held=actual,
                fit=observed,
            ),
            p / "states.pt",
        )
        for i in range(TEST):
            rows.append(
                dict(
                    n=n,
                    sample=i,
                    train_s=train_time,
                    solve_s=pred_time,
                    input_mse_x1000=fit[i].item(),
                    held_mse_x1000=mse[i].item(),
                )
            )
        with (dest / "scores.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(n, "solve", pred_time, "held", mse, "mean", mse.mean().item(), flush=True)


if __name__ == "__main__":
    main()
