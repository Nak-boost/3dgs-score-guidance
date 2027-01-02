"""生成中英文报告的全部配图。

在代码仓库根目录运行（需要 numpy、torch、matplotlib）：
    python report/画图.py
数据曲线直接读取 results/ 中的结果；重建示例用仓库代码现场重算，并与结果表核对。
"""
import csv, gzip, math, sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, ".")
from score_guidance import charts as ch
from score_guidance import diverse as dv
from score_guidance import robustness as rb, robustness_extra as rx
from score_guidance.experiment import RIGS, initialize, measure
from score_guidance.families import TRAIN, UNSEEN, objects
from score_guidance.scene import HELD, Scene, camera
from score_guidance.solver import solve as solve0, train
from score_guidance.trust import NetworkPrior, align_slots, calibrate, solve
from score_guidance.trust_study import POWER, TUNED, setup

OUT = Path(__file__).resolve().parent / "figures"
INK, MUTED, NAVY, CLAY, TEAL = ch.INK, ch.MUTED, ch.NAVY, ch.CLAY, ch.TEAL
W = 6.3
LANG = "zh"
T = lambda zh, en: zh if LANG == "zh" else en


def save(fig, name):
    ch.save(fig, OUT / f"{name}_{LANG}.png")


def picture(ax, im, title=None, below=None, heat=False, vmax=None):
    im = im.reshape(int(im.numel() ** 0.5), -1).cpu().numpy() if torch.is_tensor(im) else im
    h = ax.imshow(np.sqrt(im) if heat else im, cmap="magma" if heat else "gray", vmin=0,
                  vmax=vmax or 1, interpolation="nearest")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_visible(False)
    if title: ax.set_title(title, fontsize=8, color=INK, pad=4)
    if below: ax.set_xlabel(below, fontsize=7.5, color=MUTED, labelpad=2)
    return h


def table(path):
    with open(path) as f: return list(csv.DictReader(f))


# ---------- 现场重算的示例（与语言无关，只算一次） ----------
def compute():
    c = {}
    # 1 深度歧义：沿视线方向移动两条腿
    g = rb.chair("familiar", 1, 5)
    s = Scene(g[0], 96)
    a = camera(26, 13); depth = torch.linalg.cross(a[0], a[1])
    h = g.clone(); h[:, 0, :3] += 0.34 * depth; h[:, 3, :3] -= 0.30 * depth
    c["amb"] = [s.render(s.encode(k), [v])[0][0] for k in (g, h) for v in ((26, 13), (84, 7), (135, 28))]
    print("深度歧义：输入视角差", (c["amb"][0] - c["amb"][3]).abs().max().item())

    # 2 同规则新物体
    src = torch.stack([objects(n, 256, 1500 + j) for j, n in enumerate(TRAIN)])
    scene = Scene(src.mean((0, 1))); big = Scene(scene.mean, 96)
    data, temp = scene.encode(src.flatten(0, 1)), scene.encode(src.mean(1))
    net = train(data, 0)
    ref = {(r["family"], r["method"], r["seed"]): float(r["held_mse"]) for r in table("results/results.csv")
           if r["id"] == "0" and r["rig"] == "original" and r["views"] == "1"}
    c["main"] = {}
    for j, n in enumerate(TRAIN):
        gt = scene.encode(objects(n, 12, 31220 + j)); v = RIGS["original"][:1]
        im = scene.render(gt, v)[0]; x0, _ = initialize(scene, temp, v, im)
        held = scene.render(gt, HELD)[0]; res = {}
        for m in ("residual_only", "residual"):
            p = solve0(scene, x0, v, im, net, m)[:1]
            e = (scene.render(p, HELD)[0] - held[:1]).square().mean().item()
            want = ref[n, m, "shared" if m == "residual_only" else "0"]
            print("主实验", n, m, round(1000 * e, 4), "结果表", round(1000 * want, 4))
            assert math.isclose(e, want, rel_tol=0.02)
            res[m] = (big.render(p, [HELD[0]])[0][0], 1000 * want)
        c["main"][n] = (big.render(gt[:1], v)[0][0], big.render(gt[:1], [HELD[0]])[0][0], res)

    # 3 开关与陌生物体：取“先验误差 / 不用先验误差”处于中间的样本
    scene, dat, fresh = setup(); big = Scene(scene.mean, 96)
    temp = torch.stack([d.mean(0) for d in dat]); prior = NetworkPrior(train(torch.cat(dat), 0))
    lim = calibrate(prior, fresh); v = RIGS["original"][:1]
    def case(g, pool):
        gt = scene.encode(g); im = scene.render(gt, v)[0]; held = scene.render(gt, HELD)[0]
        x0, _ = initialize(scene, pool, v, im); xa = align_slots(scene, x0, temp)
        opt = dict(prior=prior, mode="projected", strength=TUNED)
        ps = [solve(scene, x0, v, im, prior=None, mode="none", strength=TUNED),
              solve(scene, x0, v, im, **opt), solve(scene, xa, v, im, limit=lim, power=POWER, **opt)]
        es = [1000 * (scene.render(p, HELD)[0] - held).square().mean(1) for p in ps]
        i = int((es[1] / es[0]).argsort()[len(g) // 2])
        k = HELD[0]
        return dict(input=big.render(gt[i:i+1], v)[0][0], truth=big.render(gt[i:i+1], [k])[0][0],
                    pred=[big.render(p[i:i+1], [k])[0][0] for p in ps], err=[e[i].item() for e in es],
                    mean=[round(e.mean().item(), 2) for e in es], id=i)
    c["ladder"] = case(objects("ladder", 12, 31224), scene.encode(objects("ladder", 64, 83004).mean(0, True)))
    c["exp2"] = {}
    for n in ("short_leg", "slats", "armrest", "skewed_back"):
        f = rx.chair if n in rx.CONDITIONS else rb.chair
        c["exp2"][n] = case(f(n, 100, 95001), temp)
    for n in ("ladder",): print(n, c[n]["id"], c[n]["err"], "均值", c[n]["mean"])
    for n, r in c["exp2"].items(): print(n, r["id"], r["err"], "均值", r["mean"])

    # 4 椅子图鉴
    c["gal2"] = {}
    for n in EXP2:
        f = rx.chair if n in rx.CONDITIONS else rb.chair
        g = f(n, 3, 11)[1:2]; s = Scene(g[0], 96)
        c["gal2"][n] = s.render(s.encode(g), [HELD[0]])[0][0]
    c["gal3"] = {}
    for n in KINDS:
        g = dv.chairs(n, 2, 21, 4)[1:]; s = dv.Scene(g[0], "cpu", size=96)
        c["gal3"][n] = [s.render(s.encode(g), [k])[0][0] for k in (HELD[0], (180, 0))]

    # 5 后仰与侧歪的混淆
    p, q, r = dv.to_bars(rb.chair("familiar", 1, 5))
    def back(dx, dz):
        a, b = p.clone(), q.clone()
        for pts, f in ((b[:, 8:10], 1.0), (a[:, 10:11], .48), (b[:, 10:11], .48), (a[:, 11:12], .88), (b[:, 11:12], .88)):
            pts[..., 0] += dx * f; pts[..., 2] += dz * f
        return dv.to_gaussians(a, b, r, 1)
    s32 = Scene(g0 := back(0, 0)[0]); s = Scene(g0, 96)
    view = [(26, 13)]; im = lambda sc, g, k: sc.render(sc.encode(g), k)[0][0]
    rec = back(0, -0.18); target = im(s32, rec, view)
    best = min(np.linspace(-.2, .2, 161), key=lambda t: (im(s32, back(t, 0), view) - target).square().mean())
    sk = back(best, 0)
    mse = lambda k: 1000 * (im(s32, rec, k) - im(s32, sk, k)).square().mean().item()
    c["conf"] = ([im(s, g, [k]) for g in (rec, sk) for k in ((26, 13), (84, 7), (180, 0))], best, mse(view), mse(HELD))
    print("混淆：侧歪", best, "输入视角 MSE×1000", mse(view), "新视角", mse(HELD))
    return c


EXP2 = {"familiar": ("熟悉的椅子", "Familiar"), "untied": ("深度独立变化", "Untied depth"), "corners": ("极端尺寸组合", "Extreme mix"),
        "size_1.5": ("尺寸超出 1.5 倍", "Size ×1.5"), "size_2": ("尺寸超出 2 倍", "Size ×2"), "size_3": ("尺寸超出 3 倍", "Size ×3"),
        "short_leg": ("短一条腿", "Short leg"), "crooked_0.10": ("歪腿（轻）", "Bent leg, mild"), "crooked_0.20": ("歪腿（中）", "Bent leg, mid"),
        "crooked_0.35": ("歪腿（重）", "Bent leg, strong"), "skewed_back": ("靠背侧歪", "Skewed back"), "seat_turned": ("座面换拼法", "Turned seat"),
        "slats": ("竖条靠背", "Vertical slats"), "armrest": ("有扶手", "Armrests"), "double_back": ("前后两个靠背", "Two backs"),
        "three_leg": ("三条腿", "Three legs"), "stool": ("没有靠背", "No back")}
KINDS = {"plain": ("原版", "Plain"), "crooked": ("歪腿", "Bent leg"), "skew_back": ("靠背侧歪", "Skewed back"), "short": ("短腿", "Short leg"),
         "size": ("整体尺寸", "Overall size"), "bar_tilt": ("横条翘起", "Tilted bar"), "splay": ("前腿外张", "Splayed legs"),
         "twist_back": ("靠背扭转", "Twisted back"), "seat_tilt": ("座面倾斜", "Tilted seat"), "lean": ("整体侧倾", "Leaning"),
         "recline": ("靠背后仰", "Reclined back")}
name = lambda d, k: T(*d[k])


def fig_ambiguity(c):
    fig, ax = plt.subplots(2, 3, figsize=(4.3, 3.05))
    heads = [T("输入视角", "Input view"), T("新视角 A（侧面）", "New view A (side)"), T("新视角 B（后方）", "New view B (rear)")]
    for i in range(6): picture(ax[i // 3, i % 3], c["amb"][i], heads[i] if i < 3 else None)
    for i, t in enumerate([T("正确的\n椅子", "Correct\nchair"), T("两条腿\n前后错位", "Two legs\nmisplaced\nin depth")]):
        ax[i, 0].set_ylabel(t, rotation=0, ha="right", va="center", fontsize=8, labelpad=8)
    fig.subplots_adjust(wspace=.05, hspace=.06); save(fig, "ambiguity")


def fig_main(c):
    fig, ax = plt.subplots(3, 6, figsize=(W, 3.55), gridspec_kw=dict(wspace=.05, hspace=.24))
    heads = T(["输入照片", "新视角真值", "不用先验", "误差图", "用先验", "误差图"], ["Input", "New-view truth", "No prior", "Error map", "With prior", "Error map"])
    fam = dict(chair=T("椅子", "Chair"), table=T("桌子", "Table"), shelf=T("置物架", "Shelf"))
    for i, n in enumerate(TRAIN):
        inp, truth, res = c["main"][n]
        picture(ax[i, 0], inp, heads[0] if i == 0 else None); picture(ax[i, 1], truth, heads[1] if i == 0 else None)
        for j, m in ((2, "residual_only"), (4, "residual")):
            im, e = res[m]
            picture(ax[i, j], im, heads[j] if i == 0 else None, T(f"误差 {e:.2f}", f"MSE {e:.2f}"))
            h = picture(ax[i, j + 1], (im - truth).abs(), heads[j + 1] if i == 0 else None, heat=True, vmax=.9)
        ax[i, 0].set_ylabel(fam[n], rotation=0, ha="right", va="center", fontsize=8.5, labelpad=8)
    cb = fig.colorbar(h, ax=ax, fraction=.016, pad=.015, ticks=np.sqrt([0, .05, .2, .5, .8]))
    cb.ax.set_yticklabels(["0", "0.05", "0.2", "0.5", "0.8"], fontsize=7); cb.outline.set_visible(False); cb.ax.tick_params(length=0)
    save(fig, "main")


def fig_pairs():
    acc = defaultdict(list)
    for r in table("results/results.csv"):
        if r["family"] in TRAIN and r["method"] in ("residual_only", "residual"):
            acc[r["views"], r["family"], r["id"], r["method"], r["rig"]].append(1000 * float(r["held_mse"]))
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.95))
    names = dict(chair=T("椅子", "Chair"), table=T("桌子", "Table"), shelf=T("置物架", "Shelf"))
    for ax, n, lo, hi, ticks in ((axes[0], "1", .015, 40, (.1, 1, 10)), (axes[1], "2", .0006, 4, (.001, .01, .1, 1))):
        ax.fill_between([lo, hi], [lo, hi], lo, color=ch.NAVY_WASH, lw=0, zorder=0)
        ax.plot([lo, hi], [lo, hi], color=ch.FAINT, lw=.9, zorder=1)
        for f, col in zip(TRAIN, (NAVY, CLAY, TEAL)):
            v = np.array([[np.mean([np.mean(acc[n, f, str(i), m, g]) for g in RIGS]) for m in ("residual_only", "residual")] for i in range(12)])
            ax.scatter(v[:, 0], v[:, 1], s=30, color=col, ec="white", lw=.9, alpha=.92, zorder=3)
            print("配对图", n, f, "先验更好", int((v[:, 1] < v[:, 0]).sum()), "/12", v.mean(0).round(4), "出界", ((v < lo) | (v > hi)).sum())
        ch.style(ax, ch.view(int(n), LANG)); ch.log_axis(ax); ch.log_axis(ax, "y")
        ax.set(xlim=(lo, hi), ylim=(lo, hi), xticks=ticks, yticks=ticks); ax.set_box_aspect(.82); ax.tick_params(axis="y", labelcolor=MUTED, labelsize=7.5)
        ax.text(.96, .05, T("先验有帮助", "prior helps"), transform=ax.transAxes, ha="right", fontsize=7.5, color=NAVY)
        ax.text(.04, .93, T("先验帮倒忙", "prior hurts"), transform=ax.transAxes, va="top", fontsize=7.5, color=MUTED)
        ax.set_xlabel(T("不用先验的误差", "Error without prior"))
    axes[0].set_ylabel(T("用先验的误差", "Error with prior"))
    fig.tight_layout(w_pad=2.2); ch.legend(fig, [(names[f], c, "dot") for f, c in zip(TRAIN, (NAVY, CLAY, TEAL))], .98); save(fig, "pairs")


def fig_trust():
    t = {(r["group"], r["views"], r["method"]): 1000 * float(r["held_mse"]) for r in table("results/trust/summary.csv")}
    rows = [("familiar", T("熟悉的三类家具", "Familiar furniture")), ("ladder_good", T("梯子，起点较好", "Ladder, good start")),
            ("bench_good", T("长凳，起点较好", "Bench, good start")), ("ladder_poor", T("梯子，起点较差", "Ladder, poor start")),
            ("bench_poor", T("长凳，起点较差", "Bench, poor start"))]
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.75))
    for ax, n in zip(axes, "12"):
        ch.ratios(ax, [(s, *(t[g, n, m] for m in ("none", "joint", "align_trust"))) for g, s in rows], LANG, n == "1")
        ax.set_title(ch.view(int(n), LANG), loc="left", fontsize=9.5, fontweight="medium", pad=17)
    fig.supxlabel(T("误差是“不用先验”的多少倍（对数轴）", "Error relative to no prior (log scale)"), fontsize=7.5, color=MUTED, x=.58)
    fig.tight_layout(w_pad=1.6, pad=.4); ch.gate_legend(fig, LANG); save(fig, "trust")


def strip(fig, ax, r, first):
    heads = T(["输入照片", "新视角真值", "不用先验", "总是用先验", "先验 + 开关"], ["Input", "New-view truth", "No prior", "Always use prior", "Prior + gate"])
    for j, im in enumerate([r["input"], r["truth"], *r["pred"]]):
        picture(ax[j], im, heads[j] if first else None, None if j < 2 else T("误差 ", "MSE ") + f"{r['err'][j-2]:.1f}")


def fig_cases(c):
    fig, ax = plt.subplots(1, 5, figsize=(5.4, 1.4), gridspec_kw=dict(wspace=.05)); strip(fig, ax, c["ladder"], True); save(fig, "ladder")
    fig, ax = plt.subplots(4, 5, figsize=(5.0, 4.5), gridspec_kw=dict(wspace=.05, hspace=.22))
    for i, (n, r) in enumerate(c["exp2"].items()):
        strip(fig, ax[i], r, i == 0); ax[i, 0].set_ylabel(name(EXP2, n), rotation=0, ha="right", va="center", fontsize=8, labelpad=8)
    save(fig, "exp2_cases")


def fig_gallery2(c):
    fig, ax = plt.subplots(3, 6, figsize=(W, 3.6), gridspec_kw=dict(wspace=.05, hspace=.24))
    groups = [["familiar", "untied", "corners", "size_1.5", "size_2", "size_3"],
              ["short_leg", "crooked_0.10", "crooked_0.20", "crooked_0.35", "skewed_back", None],
              ["seat_turned", "slats", "armrest", "double_back", "three_leg", "stool"]]
    for a in ax.flat: a.axis("off")
    for i, g in enumerate(groups):
        for j, n in enumerate(g):
            if n: ax[i, j].axis("on"); picture(ax[i, j], c["gal2"][n], name(EXP2, n))
    save(fig, "exp2_gallery")


def fig_rates():
    t = {(r["condition"], int(r["views"]), r["method"]): r for r in table("results/robustness/summary.csv")}
    ks = list(EXP2); cut = lambda a, b: [(k, name(EXP2, k)) for k in ks[a:b]]
    groups = [(T("训练过", "Trained"), cut(0, 1)), (T("比例变化", "Proportion"), cut(1, 7)), (T("歪斜", "Tilted"), cut(7, 11)), (T("换了拼法", "Layout"), cut(11, 17))]
    fig, ax = plt.subplots(figsize=(W, 4.5)); fig.subplots_adjust(0, 0, 1, 1)
    ch.rate_table(ax, t, groups, LANG); save(fig, "exp2_rates")


def fig_gallery3(c):
    fig, ax = plt.subplots(2, 11, figsize=(W, 1.42), gridspec_kw=dict(wspace=.05, hspace=.05))
    for j, k in enumerate(KINDS):
        t = name(KINDS, k); t = t if LANG == "zh" else t.replace(" ", "\n")
        for i in (0, 1): picture(ax[i, j], c["gal3"][k][i])
        ax[0, j].set_title(t, fontsize=7 if LANG == "zh" else 6.5, pad=3, color=INK)
    save(fig, "exp3_gallery")


def per_kind():
    """实验三：队友小网络在每种变形上的平均误差（对椅子、相机、种子求平均）。"""
    acc = defaultdict(list)
    with gzip.open("results/diverse/n12.csv.gz", "rt") as f:
        for q in csv.DictReader(f):
            if q["prior"] in ("none", "original") and q["trust"] == "0":
                acc[q["prior"], int(q["views"]), q["condition"]].append(1000 * float(q["held_mse"]))
    return {k: float(np.mean(v)) for k, v in acc.items()}


def dsum():
    return {(int(r["gaussians"]), r["prior"], int(r["kinds"]), int(r["trust"]), int(r["views"]), r["group"]): r for r in table("results/diverse/summary.csv")}


def fig_exp3():
    t = per_kind(); g = lambda p, n, k: t[p, n, k]
    ks = sorted([k for k in KINDS if k != "plain"], key=lambda k: g("original", 1, k) / g("none", 1, k))
    fig, axes = plt.subplots(1, 2, figsize=(W, 3.3))
    for ax, n in zip(axes, (1, 2)):
        ch.shifts(ax, [(name(KINDS, k), g("none", n, k), g("original", n, k)) for k in ks], LANG, n == 1)
        ax.set_title(ch.view(n, LANG), loc="left", fontsize=9.5, fontweight="medium", pad=9)
    fig.tight_layout(w_pad=2.4, pad=.4); ch.shift_legend(fig, LANG); save(fig, "exp3_change")


def fig_confusion(c):
    ims, sk, near, far = c["conf"]
    fig, ax = plt.subplots(2, 3, figsize=(4.3, 3.05))
    heads = [T("输入视角", "Input view"), T("侧面", "Side"), T("正后方", "Rear")]
    for i in range(6): picture(ax[i // 3, i % 3], ims[i], heads[i] if i < 3 else None)
    for i, t in enumerate([T("靠背后仰", "Reclined\nback"), T("靠背侧歪", "Skewed\nback")]):
        ax[i, 0].set_ylabel(t, rotation=0, ha="right", va="center", fontsize=8, labelpad=8)
    fig.subplots_adjust(wspace=.05, hspace=.06); save(fig, "confusion")


def fig_exp4():
    t = dsum(); xs = (0, 2, 4, 6); fig, axes = plt.subplots(1, 2, figsize=(W, 3.0))
    for ax, n, top, step in ((axes[0], 1, 16, 5), (axes[1], 2, 2.5, .5)):
        ch.variety(ax, xs, [(col, [float(t[12, "transformer", k, 0, n, g]["mse"]) for k in xs], float(t[12, "none", 0, 0, n, g]["mse"]))
                            for g, col in (("new", CLAY), ("seen", NAVY))], LANG, top, step, below=n == 2)
        ax.set_title(ch.view(n, LANG), loc="left", fontsize=9.5, fontweight="medium", pad=9)
    axes[0].set_ylabel(T("新视角误差 ×1000", "New-view MSE ×1000")); fig.tight_layout(w_pad=2, pad=.4); ch.variety_legend(fig, LANG); save(fig, "exp4")


def fig_exp5():
    t = dsum(); fig, axes = plt.subplots(1, 2, figsize=(W, 2.75)); fig.subplots_adjust(.07, .14, .99, .9, wspace=.16)
    for ax, n, top, step in ((axes[0], 1, 22, 5), (axes[1], 2, 2.8, .5)):
        a = [float(t[k, "none", 0, 0, n, "new"]["mse"]) for k in (12, 24, 48)]; b = [float(t[k, "transformer", 6, 0, n, "new"]["mse"]) for k in (12, 24, 48)]
        ch.columns(ax, ["12", "24", "48"], a, b, LANG, top, step, n)
        ax.set_title(ch.view(n, LANG), loc="left", fontsize=9.5, fontweight="medium", pad=9)
    axes[0].set_ylabel(T("新视角误差 ×1000", "New-view MSE ×1000")); ch.column_legend(fig, LANG, .985); save(fig, "exp5")


def fig_recon():
    d = np.load("outputs/diverse/gallery48.npz"); show = ("plain", "twist_back", "seat_tilt", "lean", "recline")
    fig, ax = plt.subplots(5, 7, figsize=(W, 4.75), gridspec_kw=dict(wspace=.05, hspace=.2))
    heads = [T("输入照片", "Input")] + [f"{v} {n}" for v in "AB" for n in T(("真值", "不用先验", "用先验"), ("truth", "no prior", "with prior"))]
    for i, k in enumerate(show):
        x, e = d[k], d[k + "_err"]
        for j, im in enumerate([x[0, 0]] + [x[m, v] for v in (1, 2) for m in range(3)]):
            picture(ax[i, j], im, heads[j] if i == 0 else None, T("误差 ", "MSE ") + f"{e[j-2]:.1f}" if j in (2, 3) else None)
        ax[i, 0].set_ylabel(name(KINDS, k).replace(" ", "\n"), rotation=0, ha="right", va="center", fontsize=8, labelpad=6)
    save(fig, "exp5_recon")


if __name__ == "__main__":
    only = "数据图" in sys.argv  # 只重画数据图，不重算示例
    c = None if only else compute()
    for LANG in [a for a in sys.argv[1:] if a in ("zh", "en")] or ("zh", "en"):
        ch.setup(LANG)
        if not only:
            for f in (fig_ambiguity, fig_main, fig_cases, fig_gallery2, fig_gallery3, fig_confusion): f(c)
        for f in (fig_pairs, fig_trust, fig_rates, fig_exp3, fig_exp4, fig_exp5, fig_recon): f()
