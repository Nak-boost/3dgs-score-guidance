"""Post hoc: why does more variety hurt reclined backs with one photograph?

Run from the repository root: python validation/confusion.py
"""

import sys

sys.path.insert(0, ".")
import torch

from score_guidance import diverse as d
from score_guidance.diverse_study import COUNT, STEPS, TOTAL, Bench

torch.backends.cuda.matmul.allow_tf32 = False
scene = d.Scene(d.chairs("plain", 4096, 100000, 1).mean(0), "cuda")
rest = [k for k in d.TRAIN_KINDS if k != "skew_back"]
recipes = {
    "plain": [],
    "plain+skew_back": ["skew_back"],
    "all six": d.TRAIN_KINDS,
    "all but skew_back": rest,
}
tests = {k: d.chairs(k, COUNT, 310000 + 10 * i, 1)
         for i, k in enumerate(["plain"] + d.TRAIN_KINDS + d.NEW_KINDS)
         if k in ("skew_back", "recline", "lean")}
for name, kinds in recipes.items():
    groups = [scene.encode(d.chairs(k, TOTAL // (len(kinds) + 1), 110000 + 10 * i, 1))
              for i, k in enumerate(["plain"] + kinds)]
    models = [("mixture", d.Mixture(groups).cuda())]
    if name in sys.argv[1:]:
        torch.manual_seed(0)
        models.append(("transformer", d.train(d.Transformer(12), torch.cat(groups), STEPS)[0]))
    for label, model in models:
        for kind, g in tests.items():
            out = []
            for n in (1, 2):
                bench = Bench(scene, scene.encode(g), COUNT, views=(n,))
                rows = [r for *_, rr in bench.run(model, 1.5) for r in rr]
                out.append(1000 * sum(r[0] for r in rows) / len(rows))
                if n == 1:
                    fit, top = 0.0, []
                    for rig, _, _, cams, gt, images, x0, _ in bench.cases:
                        x = d.solve(scene, x0, cams, images, model, 1.5)
                        fit += 1000 * (scene.render(x, cams)[0] - images).square().mean().item() / 2
                        # Offset of the top back bar: x is sideways, z is backwards.
                        move = lambda y: scene.params(y)[:, 11, :3] - scene.mean[11, :3]  # noqa: E731
                        top.append(torch.cat([move(gt), move(x)], 1)[:, [0, 2, 3, 5]].abs().mean(0))
                    top = torch.stack(top).mean(0).tolist()
            print(f"{label:11} {name:17} {kind:9} 1 photo {out[0]:5.2f}  2 photos {out[1]:5.2f} "
                  f"photo fit {fit:.3f} | |sideways| true {top[0]:.2f} found {top[2]:.2f}"
                  f" | |depth| true {top[1]:.2f} found {top[3]:.2f}", flush=True)
