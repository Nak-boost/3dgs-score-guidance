"""Compare the compact and original implementations on an unseen two-view example."""

import compact
import torch
from screen import load, model, read, s, setup, table, three, two

from score_guidance import experiment as e
from score_guidance.experiment import RIGS
from score_guidance.families import objects
from score_guidance.scene import Scene


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    cfg = read(two / "config.json")
    data = load(two / "train.pt")
    setup(cfg)
    m = model(two, 0)
    ref = s.linearize
    logs = []
    for size, k in [(64, 1.0), (64, 0.25), (128, 0.0625)]:
        sc = Scene(data.mean((0, 1)), size)
        tpl = sc.encode(data.mean(1))
        views = RIGS["original"]
        gt = sc.encode(objects("bench", 12, 31223))
        if k != 1:
            gt = gt[:2]
        y = sc.render(gt, views)[0]
        for mode in ["residual_only"] if k == 1 else ["residual_only", "residual"]:
            previous = None
            for method in ("reference", "compact"):
                if method == "reference":

                    def linear(scene, x, views, images):
                        H, g = ref(scene, x, views, images)
                        return H * k, g * k

                    s.linearize = e.linearize = linear
                else:
                    compact.enable(k)
                result = dict(
                    size=size,
                    pixel_weight=k,
                    mode=mode,
                    implementation=method,
                    status="ok",
                    max_param_delta="",
                    detail="",
                )
                try:
                    x, _ = e.initialize(sc, tpl, views, y)
                    z = e.solve(sc, x, views, y, m, mode, lam=cfg["lam"])
                    if previous is not None:
                        result["max_param_delta"] = float((z - previous).abs().max())
                    previous = z
                except (RuntimeError, AssertionError) as err:
                    result.update(status="failed", detail=str(err))
                logs.append(result)
                table(three / "solver_check.csv", logs)
                print(result, flush=True)


if __name__ == "__main__":
    main()
