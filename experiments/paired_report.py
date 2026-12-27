"""Build a printable Chinese brief and an offline comparison gallery."""

import json
import sys
from pathlib import Path

from paired_figures import LABEL, ablations, figures, score
from paired_run import CELLS, METHODS, RETEST, RETEST_METHODS
from paired_stats import assemble, retest_data

STYLE = """
*{box-sizing:border-box}body{margin:0;background:#e5ebef;color:#172f42;font:14px/1.65 "Microsoft YaHei",sans-serif}
section{width:210mm;background:white;margin:20px auto;padding:13mm 15mm;min-height:296mm}
header{color:#047569;letter-spacing:1.8px;font-weight:700;border-bottom:2px solid #127c72;padding-bottom:8px}
header span{float:right}h1{font-size:30px;line-height:1.3;margin:20px 0 12px;letter-spacing:-.4px}
h2{font-size:18px;margin:17px 0 6px}p{margin:8px 0}b,a{color:#006e65}a{text-decoration:none}
table{width:100%;border-collapse:collapse;font-size:13.3px;font-variant-numeric:tabular-nums;margin:8px 0}
td,th{padding:5px 7px;text-align:right;border-bottom:1px solid #dbE4e8}
td:first-child,th:first-child{text-align:left}th{background:#e9f0f4;color:#304e62}
aside{margin:12px 0;background:#e7f5f1;border-left:4px solid #07897c;padding:10px 14px}
small{display:block;font-size:12.4px;line-height:1.6;color:#536979;margin:6px 0}
img{display:block;width:100%;margin:12px 0}em{font-style:normal;color:#a04423}
.eq{background:#edf2f7;font:16px/1.8 Cambria,"Microsoft YaHei";padding:8px 12px;text-align:center}
nav{background:#163348;color:white;padding:12px;text-align:center}
nav a{color:#b2f9e3;margin:0 12px}.links{line-height:2.25}.links a{margin-right:18px}
@page{size:A4;margin:0}
@media print{body{background:white;print-color-adjust:exact;-webkit-print-color-adjust:exact}
nav,.online{display:none}section{margin:0;break-after:page;min-height:0}section:last-of-type{break-after:auto}}
"""


def table(headers, rows):
    return (
        "<table><thead><tr>"
        + "".join(f"<th>{s}</th>" for s in headers)
        + "</tr></thead><tbody>"
        + "".join(
            "<tr>" + "".join(f"<td>{s}</td>" for s in row) + "</tr>" for row in rows
        )
        + "</tbody></table>"
    )


def begin(i, topic, title):
    return f"<section><header>3DGS　/　{topic}<span>0{i}　/　04</span></header><h1>{title}</h1>"


def picture(name):
    return (
        f'<a href="figures/{name}.png"><img src="figures/{name}.png" alt="{name}"></a>'
    )


def document(rows, effects, rep, reffects):
    cfg = json.loads(Path("config.json").read_text())
    cfg.update(
        retest_seed=RETEST,
        retest_methods=RETEST_METHODS,
        bootstrap_seed=229,
        bootstrap_draws=4000,
        train_count=512,
        epochs_batch_size=64,
        validation_count=3,
        network_width=192,
        adamw_lr=0.002,
        noise=[0.045, 0.7],
        sigma_start=0.38,
        sigma_end=0.07,
        analytic="empirical covariance",
        rendering_scale=(32 / 48) ** 2,
    )
    Path("config.json").write_text(json.dumps(cfg, indent=2))
    html = (
        '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>生成先验与高斯重建优化｜配对实验简报</title><style>'
        + STYLE
        + "</style><body>"
    )
    html += '<nav>稀疏视角重建　<a href="#gallery">全部图片与实验数据 ↓</a>　使用浏览器打印可导出四页简报</nav>'
    html += begin(1, "配对实验简报", "生成先验与数学优化各自改善了什么？")

    def change(a, b, v, data=effects):
        return next(
            r
            for r in data
            if r["target"] == 0
            and r["base"] == a
            and r["variant"] == b
            and r["views"] == v
        )

    def drop(a, b, v, data=effects):
        return f"{change(a, b, v, data)['drop_pct']:.1f}%"

    html += f"""<aside>在三档目标与重建点数匹配时，<b>去噪网络与阻尼 Gauss–Newton（GN）联合更新</b>相对纯光度 Adam，单、双视角的新视角均方误差分别下降 <b>{drop("adam", "joint", 1)}</b> 和 <b>{drop("adam", "joint", 2)}</b>。其中更稳定的收益来自求解器。单视角下，单独使用 GN 的平均误差更低。</aside>
    <p>每类取 6 个新物体，分别生成 12、48、96 点版本。各方法从同类别、同预算的训练均值开始，不预热。每个物体用 1 或 2 张 48² 图重建，另用 4 个从未参与优化的 96² 视角评分。</p>
    <h2>主结果　<span style="font-weight:400">三类别、三档匹配条件等权平均</span></h2>"""
    lines = []
    for m, k in [(m, 24) for m in METHODS] + [("adam", 96)]:
        vals = [
            f"{score(rows, m, v, k=k, key=key):.{digits}f}"
            for key, digits in [("mse", 3), ("psnr", 2), ("batch_s", 2)]
            for v in (1, 2)
        ]
        lines.append([LABEL[m] + (" · 96 步" if k == 96 else ""), *vals])
    html += table(
        [
            "方法 / 默认 24 步",
            "单 MSE↓",
            "双 MSE↓",
            "单 dB↑",
            "双 dB↑",
            "单 / s",
            "双 / s",
        ],
        lines,
    )
    html += """<small>全文 MSE 均乘 1000。PSNR 先按每个物体的四视角 MSE 计算，再跨种子与物体平均，因此两种指标的排名可能不同。耗时为 6 件一批的累计迭代秒数，排除训练和评分，受 CPU 并发影响。</small>
    <h2>固定一个因素，再看另一个因素</h2>"""

    def effect_cell(r):
        pct = r["drop_pct"]
        tag = "b" if pct >= 0 else "em"
        return f"<{tag}>{pct:+.1f}%</{tag}>　{r['wins']}/18"

    html += table(
        ["配对变化", "单视角降幅 / 胜数", "双视角降幅 / 胜数"],
        [
            [
                f"{LABEL[a]} → {LABEL[b]}",
                *[effect_cell(change(a, b, v)) for v in (1, 2)],
            ]
            for a, b in [
                ("adam", "adam_prior"),
                ("gn", "joint"),
                ("adam", "gn"),
                ("adam_prior", "joint"),
            ]
        ],
    )
    html += """<small>正值为改善。先对同一物体的两个网络种子取均值，再对同一编号的三档细节取均值。胜数按类别内 6 个编号配对统计。传统方法和仅 GN 无随机网络，每种条件只求解一次。</small>"""

    def interval(r):
        return f"[{r['ci025']:.3f}, {r['ci975']:.3f}]"

    html += f"""<p>固定 GN 加入网络，单、双视角的误差减少量的区间分别为 {interval(change("gn", "joint", 1))} 和 {interval(change("gn", "joint", 2))}（95% 配对 bootstrap 区间）。双视角区间跨零，不能据此认定网络有稳定增益。</p>
    <h2>比较范围</h2><p>传统基线采用同一渲染器上的光度损失 Adam，学习率 {cfg["lr"]} 由独立验证集选择。全部方法共享类别模板信息，只优化中心与协方差。实验使用合成灰度图、已知正交相机和有序高斯，不包含真实图像、颜色学习、动态增密或剪枝，结论限于本设置。</p></section>"""
    html += begin(2, "定性对比", "从观测图转到新视角，误差出现在哪里？")
    html += """<p>固定各类第一个物体、同一个留出角度。上方是重建，下方热图显示对应像素的绝对误差，越亮偏差越大。最右列为补充的解析先验实验，见第 4 页。</p>"""
    html += picture("view_48_48_1")
    html += """<aside><b>观察轮圈和楼阁边缘。</b> 自行车的轮圈在新视角出现错位，网络与 GN 联合更新后，误差比仅 GN 更大。相同设置下，客机翼尖与楼阁的误差有所减小。解析先验明显减少了这三个示例中的亮色区域。</aside>
    <p>图中数字只代表这一张留出图。正文统计包含其余五个物体和所有留出相机，避免按最佳样本判断方法。完整图集还提供双视角、点数不匹配与独立复验对照。</p></section>"""
    html += begin(3, "条件变化", "更多高斯、更多训练和更多迭代有用吗？")
    html += picture("curves")
    html += "<h2>拆开目标复杂度与重建预算</h2>"

    def fmt(x):
        return f"{x:.4f}" if x < 0.01 else f"{x:.3f}"

    def pair(m, t, n):
        return " / ".join(fmt(score(rows, m, v, t, n)) for v in (1, 2))

    html += table(
        ["目标 → 预算", *[LABEL[m] for m in METHODS]],
        [
            [f"{t} → {n}", *[pair(m, t, n) for m in METHODS]]
            for t, n in [(12, 12), (12, 48), (48, 48), (96, 12), (96, 48), (96, 96)]
        ],
    )
    html += """<small>每格为单 / 双视角 MSE，24 步、网络 200 轮。目标点数表示不同细节模板。固定 48 点预算读第 2、3、5 行，固定 96 点目标读末三行。预算变化也会改变部件布局和网络维度。</small>
    <p><b>高斯数。</b> 目标固定为 96 点时，增加预算整体有利。目标只有 12 点时，换成 48 点模板反而引入多余结构。单视角匹配 12 点时，网络使 GN 误差下降 86.8%，匹配 96 点时却升高 16.8%。</p>
    <p><b>训练与迭代。</b> 48 点单视角中，网络从 8 轮训至 200 轮，Adam 加先验从 6.028 降至 5.495，联合更新从 3.969 升至 4.474。三档单视角联合误差在第 6、12、24 步为 3.103、3.205、3.591。双视角则逐步下降。</p></section>"""
    html += begin(4, "数学方法与独立复验", "先验决定更新方向，渲染残差修正位移")
    html += """<p>将高斯中心和对数协方差标准化为 x，输入残差 r = R(x) − I，雅可比为 J。两者同时乘 32/48。训练时对干净形状加高斯噪声，以均方损失学习预测噪声。重建时冻结网络，根据当前 x 和 log σ 预测噪声 ε，得到位移 d = −0.18 σε，σ 在 24 步内从 0.38 等比降至 0.07。联合更新求解</p>
    <div class="eq">minᵥ　‖v − d‖² + 10 ‖r + Jv‖²　　 ⇒　　 (I + 10 JᵀJ) v = d − 10 Jᵀr</div>
    <p>令 P = (I + 10 JᵀJ)⁻¹，用 Cholesky 解方程。仅 GN 令 d = 0。联合更新为 Pd − 10 PJᵀr。相机看不到的方向满足 Jv = 0，先验在这些方向的分量得以保留。Adam 直接加先验时，将 d 加到光度 Adam 步上。从 Adam 加先验切换到联合更新，观测步和先验投影同时改变。下表增加 Adam 加投影组，单独检查投影的影响。</p>
    <h2>用解析先验检验网络以外的形状信息</h2>
    <p>从相同训练形状估计协方差 Σ，假设标准化形状服从零均值高斯分布。将网络位移替换为条件均值给出的收缩量 d = −0.18 σ²(Σ + σ²I)⁻¹x。主集探索中，解析先验加 GN 的单、双视角 MSE 为 1.434、1.119。随后更换测试种子，另取每类 6 个物体复验，限 48 和 96 点匹配条件。</p>"""
    html += table(
        ["独立复验 · 24 步", "48 单", "48 双", "96 单", "96 双", "平均单", "平均双"],
        [
            [
                LABEL[m],
                *[fmt(score(rep, m, v, n, n)) for n in (48, 96, 0) for v in (1, 2)],
            ]
            for m in RETEST_METHODS
        ],
    )
    html += f"""<aside>在独立复验中，固定 GN 加解析先验，单、双视角误差分别下降 <b>{drop("gn", "gaussian", 1, reffects)}</b> 和 <b>{drop("gn", "gaussian", 2, reffects)}</b>。五组中平均误差最低的是 <b>Adam 直接加解析先验</b>。将 d 换为 Pd 后双视角误差升高，再将 Adam 换为 GN，平均误差变化很小。</aside>
    <h2>复现条件与局限</h2>
    <p>每类每档 512 个训练形状。网络含两个宽度 192 的隐藏层，以 AdamW 训练，批量 64，每轮 8 步，种子 0、1。独立验证集每类 3 件，以 48 点单、双视角平均误差从 0.01、0.03、0.08 选 Adam 学习率。区间按类别分层、按编号配对重采样 4000 次，未计训练集波动。</p>
    <small>每类样本较少，解析先验依赖同类部件按序对应。训练、验证、主测试和复验种子依次为 4388、82215、91027、173021。训练曲线、逐相机数据、各类标准差和配对区间见配套 CSV。</small></section>"""
    html += '<section class="online" id="gallery"><h1>原图与数据</h1><div class="links"><a href="figures/ablations.png">配对消融图</a><a href="figures/curves.png">条件变化图</a>'
    for prefix, cells in [("view", CELLS), ("test", [(48, 48), (96, 96)])]:
        html += "<h2>" + ("主集对照" if prefix == "view" else "独立复验") + "</h2>"
        for t, n in cells:
            html += (
                "".join(
                    f'<a href="figures/{prefix}_{t}_{n}_{v}.png">{t} → {n} 点 · {v} 视角</a>'
                    for v in (1, 2)
                )
                + "<br>"
            )
    html += "<h2>数据表与说明</h2>"
    for name, title in [
        ("samples", "主集逐样本"),
        ("objects", "种子均值"),
        ("summary", "分组统计"),
        ("effects", "配对效应"),
        ("training", "网络训练"),
        ("validation", "验证集"),
        ("retest", "复验逐样本"),
        ("retest_summary", "复验汇总"),
        ("retest_effects", "复验效应"),
    ]:
        html += f'<a href="{name}.csv">{title}</a>'
    html += '<a href="config.json">配置</a><a href="README.md">字段说明</a></div></section></body></html>'
    Path("index.html").write_text(html, encoding="utf-8")
    Path("README.md").write_text(
        Path(__file__).with_name("paired.md").read_text(encoding="utf-8-sig"),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main, effects = assemble()
    rep, reffects = retest_data()
    if "--reuse-figures" not in sys.argv:
        figures(main)
    ablations(effects)
    document(main, effects, rep, reffects)
