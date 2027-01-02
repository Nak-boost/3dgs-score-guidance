"""Shared look and chart forms for every data figure. Needs matplotlib (optional).

Each function draws on the axes it is given, in Chinese ("zh") or English ("en").
"""

import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import NullLocator

INK, MUTED, FAINT, HAIR = "#1d2733", "#6b7683", "#a3acb7", "#e6e9ed"
NAVY, CLAY, TEAL, STONE = "#1f5fa8", "#d9603b", "#1a9a86", "#b9c1cb"  # Checked for color blindness.
NAVY_WASH, CLAY_WASH = "#f1f6fb", "#fdf4f0"
RAMPS = {
    "repair": LinearSegmentedColormap.from_list("repair", ["#f4f6f8", "#cfdff0", "#7ea9d6", "#1f5fa8"]),
    "harm": LinearSegmentedColormap.from_list("harm", ["#f4f6f8", "#f8ddd2", "#eba388", "#d9603b"]),
}
CACHE = Path(tempfile.gettempdir()) / "score-guidance-fonts"


def faces(pattern, family):
    """matplotlib only sees the first face of a .ttc file, so unpack the weights."""
    found = sorted(Path("/System/Library").glob(pattern))
    if not found:
        return
    from fontTools.ttLib import TTCollection

    CACHE.mkdir(exist_ok=True)
    wanted = {f"{family} {w}".strip(): w for w in ("", "Regular", "Medium", "Semibold")}
    if not list(CACHE.glob(f"{family}*")):
        for face in TTCollection(str(found[0])).fonts:
            name = face["name"].getDebugName(4)
            if name in wanted:
                suffix = "otf" if "CFF " in face else "ttf"
                face.save(CACHE / f"{name}.{suffix}")
    for path in CACHE.glob(f"{family}*"):
        font_manager.fontManager.addfont(str(path))


def setup(lang="zh"):
    faces("AssetsV2/com_apple_MobileAsset_Font*/*/AssetData/PingFang.ttc", "PingFang SC")
    faces("Fonts/HelveticaNeue.ttc", "Helvetica Neue")
    cjk = ["PingFang SC", "Hiragino Sans GB", "Noto Sans CJK SC", "Microsoft YaHei"]
    latin = ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"]
    have = {f.name for f in font_manager.fontManager.ttflist}
    plt.rcParams.update({
        "font.family": [f for f in (cjk + latin if lang == "zh" else latin) if f in have],
        "font.size": 8, "axes.labelsize": 7.5, "xtick.labelsize": 7.5, "ytick.labelsize": 8,
        "axes.unicode_minus": False, "text.color": INK, "axes.labelcolor": MUTED,
        "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
    })


def style(ax, title=None, grid=None):
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, colors=MUTED, pad=5)
    ax.tick_params(axis="y", labelcolor=INK if grid != "y" else MUTED)
    ax.set_axisbelow(True)
    if grid:
        ax.grid(axis=grid, color=HAIR, lw=0.6)
    if title:
        ax.set_title(title, loc="left", fontsize=9.5, fontweight="medium", color=INK, pad=9)


def view(n, lang):
    return {1: ("单视角", "One view"), 2: ("双视角", "Two views")}[n][lang == "en"]


def log_axis(ax, axis="x"):
    getattr(ax, f"set_{axis}scale")("log")
    a = getattr(ax, axis + "axis")
    a.set_major_formatter(lambda v, _: f"{v:g}")
    a.set_minor_locator(NullLocator())


def dot(ax, x, y, color, size=34, hollow=False, **kw):
    """A marker with a white ring, so it stays clear where marks meet."""
    ax.scatter(x, y, s=size * 1.9, color="white", lw=0, zorder=3)
    ax.scatter(x, y, s=size * (0.7 if hollow else 1), color="white" if hollow else color,
               ec=color, lw=1.3 if hollow else 0, zorder=4, **kw)


def legend(fig, items, y=1.0, x=0.5):
    """items: (label, color, 'dot' | 'ring' | 'bar' | 'dash')."""
    shape = {
        "dot": dict(marker="o", ls="", ms=6), "bar": dict(marker="s", ls="", ms=6.5),
        "ring": dict(marker="o", ls="", ms=5.2, mfc="white", mew=1.3), "dash": dict(ls=(0, (3, 2)), lw=1.2),
    }
    handles = [plt.Line2D([], [], color=c, label=t, **shape[k]) for t, c, k in items]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(x, y), ncol=len(items), frameon=False,
               fontsize=8, handletextpad=0.3, columnspacing=2.2, handlelength=1.5)


def ratios(ax, rows, lang, names=True, lim=(0.0035, 90)):
    """rows: (name, error without prior, always with prior, prior and gate)."""
    ax.axvspan(lim[0], 1, color=NAVY_WASH, lw=0, zorder=0)
    ax.axvspan(1, lim[1], color=CLAY_WASH, lw=0, zorder=0)
    for i, (_, base, *values) in enumerate(rows):
        if i:
            ax.axhline(i - 0.5, color="white", lw=2, zorder=1)
        for value, color, dy in zip(values, (CLAY, NAVY), (-0.17, 0.17)):
            r = value / base
            ax.plot([1, r], [i + dy] * 2, color=color, lw=2, alpha=0.45, zorder=2)
            dot(ax, r, i + dy, color, 26)
            left = r < 0.9
            text = f"{r:.1f}×" if r >= 10 else f"{r:.2f}×"
            ax.annotate(text, (r, i + dy), (-7 if left else 7, 0), textcoords="offset points",
                        ha="right" if left else "left", va="center", fontsize=7, color=INK)
    ax.axvline(1, color=MUTED, lw=0.9, zorder=2)
    style(ax)
    log_axis(ax)
    ax.set(xlim=lim, ylim=(len(rows) - 0.5, -0.5), xticks=(0.01, 0.1, 1, 10))
    ax.set_xticklabels(["0.01×", "0.1×", "1×", "10×"])
    ax.set_yticks(range(len(rows)), [r[0] for r in rows] if names else [""] * len(rows))
    for x, ha, t, c in ((0.0, "left", ("← 比不用先验好", "← better than no prior"), NAVY),
                        (1.0, "right", ("更差 →", "worse →"), CLAY)):
        ax.text(x, 1.015, t[lang == "en"], transform=ax.transAxes, ha=ha, va="bottom", fontsize=7, color=MUTED)


def gate_legend(fig, lang, y=1.0):
    legend(fig, [(("总是用先验", "Always use prior")[lang == "en"], CLAY, "dot"),
                 (("先验 + 开关", "Prior + gate")[lang == "en"], NAVY, "dot")], y)


def rate_table(ax, table, groups, lang, views=(1, 2)):
    """Repair and harm rates as tinted tiles. table[condition, views, method] -> row."""
    en, x0, xs, heads = lang == "en", 0, [], []
    for n in views:
        for metric in ("repair", "harm"):
            heads.append((x0, n, metric))
            for method in ("net", "net_trust"):
                xs.append((x0, n, metric, method))
                x0 += 1
            x0 += 0.22
        x0 += 0.35
    right, y = x0 - 0.57, 0
    for g, (group, names) in enumerate(groups):
        if g:
            ax.plot([-4.15 if not en else -4.3, right], [y + 0.12] * 2, color=HAIR, lw=0.8)
            y += 0.28
        ax.text(-4.1 if not en else -4.25, y + 0.5, group, va="center", fontsize=8, fontweight="medium", color=INK)
        for key, label in names:
            ax.text(-0.18, y + 0.5, label, ha="right", va="center", fontsize=8, color=INK)
            for x, n, metric, method in xs:
                v = 100 * float(table[key, n, method][metric])
                color = RAMPS[metric](v / 100)
                ax.add_patch(FancyBboxPatch((x + 0.06, y + 0.12), 0.88, 0.76, lw=0, fc=color,
                                            boxstyle="round,pad=0,rounding_size=0.13"))
                light = np.dot(to_rgb(color), (0.299, 0.587, 0.114)) < 0.6
                ax.text(x + 0.5, y + 0.5, f"{v:.0f}", ha="center", va="center", fontsize=7.5,
                        color="white" if light else (FAINT if v < 0.5 else INK), fontweight="medium" if light else "normal")
            y += 1
    for x, n, metric in heads:
        ax.text(x + 1, -0.95, {"repair": ("修复率 %", "Repaired %"), "harm": ("变差率 %", "Worsened %")}[metric][en],
                ha="center", va="center", fontsize=8, color=INK)
        for k, t in enumerate((("仅先验", "Prior"), ("加开关", "+ Gate"))):
            ax.text(x + k + 0.5, -0.32, t[en], ha="center", va="center", fontsize=6.8, color=MUTED)
        if metric == "repair":
            ax.plot([x + 0.06, x + 4.16], [-1.42] * 2, color=INK, lw=0.8)
            ax.text(x + 2.11, -1.9, view(n, lang), ha="center", va="center", fontsize=9.5, fontweight="medium")
    ax.set(xlim=(-4.35, right + 0.05), ylim=(y + 0.1, -2.35))
    ax.axis("off")


def shifts(ax, rows, lang, names=True):
    """rows: (name, error without prior, error with prior) on a log axis."""
    for i, (_, a, b) in enumerate(rows):
        color = CLAY if b > a else NAVY
        ax.axhline(i, color=HAIR, lw=0.6, zorder=0)
        x = np.geomspace(a, b, 60)  # Fades in from the starting point.
        for k in range(59):
            ax.plot(x[k:k + 2], [i, i], color=color, lw=2.4, alpha=0.08 + 0.6 * k / 58, zorder=2, solid_capstyle="butt")
        dot(ax, a, i, FAINT, 26, hollow=True)
        dot(ax, b, i, color, 30)
        ax.text(1.16, i, f"{100 * (b / a - 1):+.0f}%".replace("-", "−"), transform=ax.get_yaxis_transform(),
                ha="right", va="center", fontsize=8, fontweight="medium", color=INK)
    style(ax)
    log_axis(ax)
    ax.set_ylim(len(rows) - 0.4, -0.6)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows] if names else [""] * len(rows))
    ax.text(1.16, 1.02, ("误差变化", "Change")[lang == "en"], transform=ax.transAxes, ha="right", va="bottom", fontsize=7, color=MUTED)
    ax.set_xlabel(("新视角误差 ×1000（对数轴）", "New-view MSE ×1000 (log scale)")[lang == "en"])


def shift_legend(fig, lang, y=1.0):
    en = lang == "en"
    legend(fig, [(("不用先验", "No prior")[en], FAINT, "ring"), (("用先验，误差变小", "With prior, error down")[en], NAVY, "dot"),
                 (("用先验，误差变大", "With prior, error up")[en], CLAY, "dot")], y)


def variety(ax, xs, series, lang, top, step, below=False, digits=2):
    """series: (color, errors with prior, error without prior)."""
    en = lang == "en"
    for color, y, base in series:
        ax.axhline(base, color=color, lw=1.1, ls=(0, (3, 2.2)), alpha=0.8, zorder=1)
        ax.text(xs[-1] + 0.35, base + top * 0.014, f"{base:.{digits}f}", ha="right", va="bottom", fontsize=7.5, color=INK)
        ax.plot(xs, y, color=color, lw=1.9, zorder=2)
        for x, v in zip(xs, y):
            dot(ax, x, v, color, 24)
            ax.annotate(f"{v:.{digits}f}", (x, v), (0, -7 if below else 7), textcoords="offset points",
                        ha="center", va="top" if below else "bottom", fontsize=7.5, color=INK)
    style(ax, grid="y")
    ax.set(xlim=(xs[0] - 0.45, xs[-1] + 0.45), ylim=(0, top), xticks=xs, yticks=np.arange(0, top, step))
    ax.set_xlabel(("训练时加入几种变形", "Deformation kinds used in training")[en])


def variety_legend(fig, lang, y=1.0, x=0.5):
    en = lang == "en"
    legend(fig, [(("没练过的 4 种", "4 held-out kinds")[en], CLAY, "dot"), (("训练用的 6 种", "6 training kinds")[en], NAVY, "dot"),
                 (("虚线：不用先验", "Dashed: no prior")[en], MUTED, "dash")], y, x)


def columns(ax, labels, base, prior, lang, top, step, digits=1):
    """Slim paired columns; the pill gives the error reduction."""
    width, lim = 0.2, len(labels) - 0.5
    ax.set(xlim=(-0.5, lim), ylim=(0, top), yticks=np.arange(0, top * 0.95, step))
    box = ax.get_position()
    w, h = ax.figure.get_size_inches()
    ratio = (box.width * w / (lim + 0.5)) / (box.height * h / top)  # Data units to round corners evenly.
    for i, (a, b) in enumerate(zip(base, prior)):
        for x, v, color in ((i - 0.13, a, STONE), (i + 0.13, b, NAVY)):
            r = width * 0.28
            ax.add_patch(FancyBboxPatch((x - width / 2, -top * 0.1), width, v + top * 0.1, lw=0, fc=color, zorder=2,
                                        boxstyle=f"round,pad=0,rounding_size={r}", mutation_aspect=ratio))
            ax.text(x, v + top * 0.018, f"{v:.{digits}f}", ha="center", va="bottom", fontsize=7.5, color=INK, zorder=4)
        ax.text(i, top * 0.955, f"−{100 * (1 - b / a):.0f}%", ha="center", va="center", fontsize=8, fontweight="medium", color=NAVY,
                bbox=dict(boxstyle="round,pad=0.35,rounding_size=0.8", fc="#e8f0f8", ec="none"))
    style(ax, grid="y")
    ax.axhline(0, color=STONE, lw=0.9, zorder=3)
    ax.set_xticks(range(len(labels)), labels)
    ax.set_xlabel(("每把椅子的椭球数", "Ellipsoids per chair")[lang == "en"])


def column_legend(fig, lang, y=1.0, x=0.5):
    en = lang == "en"
    legend(fig, [(("不用先验", "No prior")[en], STONE, "bar"), (("Transformer 先验", "Transformer prior")[en], NAVY, "bar")], y, x)


def save(fig, path, dpi=300):
    fig.savefig(path, dpi=dpi, facecolor="white", bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
