"""Build a local Chinese report and cross-stage comparisons from the saved experiment outputs."""

from pathlib import Path

import numpy as np
import torch
from audit import categories, rows, stages
from fonts import font
from PIL import Image, ImageDraw
from screen import load, one, read, two

from score_guidance.families import UNSEEN
from score_guidance.figures import heat
from score_guidance.scene import HELD, Scene

labels = ["原始基线", "阶段一 · 调参", "阶段二 · 训练", "阶段三 · 64²", "阶段三 · 128²"]
names = dict(zip(categories, ["椅子", "桌子", "置物架", "长凳", "梯子"]))
names["seen"] = "训练类别合计"


def fmt(v):
    return f"{v:.5f}" if v < 0.1 else f"{v:.4f}" if v < 1 else f"{v:.3f}"


def grid(n, states):
    im = Image.new("RGB", (1570, 1690), "#ffffff")
    d = ImageDraw.Draw(im)

    def label(x, y, txt, sz=24, color="#152e40", bold=False, anchor="lm"):
        d.text((x, y), txt, font=font(sz, bold), fill=color, anchor=anchor)

    d.rectangle((0, 0, 1569, 127), fill="#112f43")
    label(
        42,
        43,
        ("单" if n == 1 else "双") + "视角重建  /  各阶段对照",
        38,
        "white",
        True,
    )
    label(
        44,
        96,
        "每类固定取编号 0、原始相机组、模型种子 0。图为第一个留出视角，数字为四个留出视角的平均 MSE × 1000。",
        22,
        "#cfe6ed",
    )
    centers = [236 + 230 * i for i in range(6)]
    for x, txt in zip(centers, ["真值"] + labels):
        label(x, 174, txt, 24, "#126e69", True, "mm")
    for j, c in enumerate(categories):
        y = 210 + 278 * j
        label(25, y + 55, names[c], 25, bold=True)
        label(25, y + 95, "留出类" if j > 2 else "同类新样本", 16, "#577280")
        d.line((25, y + 259, 1535, y + 259), fill="#d4dfe2", width=2)
        scores = []
        for a, st in enumerate(states):
            sc = Scene(st["mean"], 32)
            gt = st[c][0]
            pred = st[c, "original", n, "residual", 0][0]
            truth, z = sc.render(torch.stack([gt, pred]), HELD)[0].view(2, 4, 32, 32)
            error = (z - truth).abs()
            scores.append(error.square().mean().item() * 1000)

            def gray(t):
                return Image.fromarray((255 * t.clamp(0, 1)).byte().numpy())

            def tile(pic, x, yy, size):
                im.paste(
                    pic.resize((size, size), Image.Resampling.NEAREST),
                    (x - size // 2, yy),
                )

            if a == 0:
                tile(gray(truth[0]), centers[0], y + 12, 158)
                label(centers[0], y + 206, "参考图", 19, "#577280", anchor="mm")
            tile(gray(z[0]), centers[a + 1], y, 110)
            tile(heat(error[0]), centers[a + 1], y + 113, 110)
        for a, v in enumerate(scores):
            label(
                centers[a + 1],
                y + 242,
                fmt(v),
                20,
                "#08786d" if v == min(scores) else "#152e40",
                v == min(scores),
                "mm",
            )
    label(
        44,
        1638,
        "每列上方为重建图，下方为绝对误差。统一按 32 × 32 重新渲染，误差图越亮表示偏差越大。",
        22,
        "#405b69",
    )
    im.paste(heat(np.tile(np.linspace(0, 1, 230) ** 2, (14, 1))), (1260, 1629))
    label(1260, 1661, "0", 16)
    label(1490, 1661, "1", 16, anchor="rm")
    im.save("comparison_" + str(n) + "v.png")


def report_html():
    data = rows(Path("comparison.csv"))

    def value(i, c, n, col="held_mse_eval32_x1000", protocol="main"):
        return float(
            next(
                r[col]
                for r in data
                if r["stage"] == stages[i].as_posix()
                and r["family"] == c
                and int(r["views"]) == n
                and r["protocol"] == protocol
            )
        )

    def tab(head, body):
        return (
            '<div class="scroll"><table><thead><tr>'
            + "".join("<th>" + h + "</th>" for h in head)
            + "</tr></thead><tbody>"
            + "".join(
                "<tr>"
                + "".join("<td>" + str(cell) + "</td>" for cell in line)
                + "</tr>"
                for line in body
            )
            + "</tbody></table></div>"
        )

    def metric_table(cats, col="held_mse_eval32_x1000", protocol="main"):
        body = []
        for c in cats:
            for n in [1, 2]:
                vals = [value(i, c, n, col, protocol) for i in range(5)]
                body.append(
                    [names[c], str(n) + " 张"]
                    + [
                        "<strong>" + fmt(v) + "</strong>" if v == min(vals) else fmt(v)
                        for v in vals
                    ]
                )
        return tab(["类别", "输入"] + labels, body)

    conf = []
    for i, p in enumerate(stages):
        cfg = read(p / "config.json")
        secs = 0 if i == 0 else read(p / "timing.json")["evaluation_seconds"]
        if i in (1, 2):
            secs += read(p / "selection.json")["screen_seconds"]
        conf.append(
            [
                labels[i],
                str(cfg["size"]) + "²",
                cfg["steps"],
                cfg["lam"],
                cfg["strength"],
                cfg["count"],
                cfg["width"],
                cfg["train_steps"],
                f"{secs:.0f} 秒" if i else "约 164 秒*",
            ]
        )
    body = []
    for i, p in enumerate(stages):
        a, b = [value(i, "seen", n) for n in (1, 2)]
        x, y = [value(i, "seen", n, "improvement_pct_vs_baseline") for n in (1, 2)]
        u, v = [value(i, "seen", n, "chamfer") for n in (1, 2)]
        body.append(
            [
                labels[i],
                fmt(a),
                f"{x:.1f}%" if i else "—",
                fmt(b),
                f"{y:.1f}%" if i else "—",
                f"{u:.6f}",
                f"{v:.6f}",
            ]
        )
    diff = [value(2, "seen", n, "improvement_pct_vs_baseline") for n in (1, 2)]
    html = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>稀疏视角三维重建 · 三阶段实验</title>
<style>
*{box-sizing:border-box}body{margin:0;color:#183247;font:16px/1.8 "Microsoft YaHei",sans-serif;background:#f1f5f5}main{max-width:1120px;margin:auto;padding:34px 4% 80px;background:white}header{background:#122f44;color:white}header div{max-width:1120px;margin:auto;padding:38px 4%}header p{color:#c0dfe0;margin:5px 0}h1{font-size:clamp(25px,4vw,38px);line-height:1.4;margin:12px 0}h2{font-size:23px;border-top:1px solid #c4d4d7;padding-top:24px;margin-top:40px}a,strong{color:#00736c;font-weight:bold}a{text-underline-offset:4px}a:hover{color:#9c4d12}header a{color:#a8ece3;margin-right:18px}.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;white-space:nowrap;font-variant-numeric:tabular-nums;font-size:15px}td,th{text-align:right;padding:10px 12px;border-bottom:1px solid #d8e3e4}td:first-child,th:first-child{text-align:left}th{background:#173e53;color:white}tr:nth-child(even){background:#f2f7f7}img{width:100%;height:auto;margin-top:16px}details{border-left:3px solid #a7d5cf;padding:10px 18px;margin:15px 0;background:#f7fafb}summary{cursor:pointer;font-weight:bold}small{color:#476270;display:block;margin-top:12px}article{border-left:4px solid #0a8277;padding:10px 20px;background:#e9f6f4}code{font-size:14px;overflow-wrap:anywhere}p{margin:14px 0}
</style><header><div><p>3DGS　 /　60 个物体　 /　2 组相机　 /　2 个模型种子</p><h1>稀疏视角三维重建的三阶段实验</h1><nav><a href="#summary">主要结果</a><a href="#examples">样本图</a><a href="#classes">分类结果</a><a href="#design">参数与验证</a><a href="#files">原始数据</a></nav></div></header><main>"""
    html += f"<article>在椅子、桌子和置物架的 36 个新物体上，阶段二相对基线的单、双视角误差分别下降 <strong>{diff[0]:.1f}%</strong> 和 <strong>{diff[1]:.1f}%</strong>。长凳和梯子未参与训练，单独报告。</article>"
    html += '<h2 id="summary">联合求解在训练类别新物体上的表现</h2><p>各阶段均将重建参数放回同一个 32 × 32 渲染器。下表列出四个留出视角的 MSE × 1000 和三维高斯中心的双向平均最近邻距离，二者越低越好。降幅以原始基线为参照。</p>'
    html += tab(
        ["实验", "单视角", "降幅", "双视角", "降幅", "单视角距离", "双视角距离"], body
    )
    html += "<small>每个物体先对两组相机和模型种子取平均，再按物体平均。百分比由未舍入数值计算。表中分组误差不可直接代表真实照片的重建效果。</small>"
    html += '<h2 id="examples">同一物体在各阶段的重建效果</h2><p>每类固定展示第一个样本。点击图片可查看原图，图中数字为单个样本的结果。</p>'
    for n in [1, 2]:
        html += f'<details {"open" if n == 1 else ""}><summary>{n} 张输入图</summary><a href="comparison_{n}v.png"><img src="comparison_{n}v.png" alt="{n} 张输入图的比较"></a></details>'
    html += (
        '<h2 id="classes">按类别查看误差</h2><p>同一行最小值以绿色标注。主实验用训练类别的平均形状初始化，长凳、梯子没有提供同类参考模板。</p>'
        + metric_table(categories)
    )
    html += (
        "<details><summary>额外提供同类模板的诊断实验</summary>"
        + metric_table(UNSEEN, protocol="assisted")
        + "</details>"
    )
    html += (
        "<details><summary>各自原始分辨率的留出视角误差</summary>"
        + metric_table(("seen",) + categories, "held_mse_native_x1000")
        + "</details>"
    )
    html += '<h2 id="design">实验参数与验证过程</h2>' + tab(
        [
            "实验",
            "输入",
            "迭代",
            "权重",
            "强度",
            "每类样本",
            "宽度",
            "训练步数",
            "用时",
        ],
        conf,
    )
    html += "<small>* 基线为此前运行时的程序计时，使用两个 CPU 线程。阶段一、二包括筛选与正式评测，按 5 个进程分组。阶段三每档使用 7 个进程，复用阶段二权重。计时不含失败试验、数据审计及跨阶段报告生成，不能直接解释为单次算法提速。</small>"
    html += "<p>阶段一用 24 个独立验证物体筛选 10 组参数。评分取单、双视角误差的几何平均值，在最低值的 105% 以内优先选迭代步数少的配置。阶段二保留三个宽度的两个训练检查点，从加宽并完成 5000 步的候选中选验证分数最低者。两阶段筛选均只用原始相机组、种子 0，正式测试再使用两组相机和两个种子。前期探索曾查看过测试集表现，因此结果属于课程实验。</p>"
    for p, title in [(one, "阶段一 · 参数筛选"), (two, "阶段二 · 训练配置")]:
        chosen = read(p / "selection.json")["run"]
        vals = []
        for row in rows(p / "validation.csv"):
            vals.append(
                [
                    row["run"] + (" ✓" if row["run"] == chosen else ""),
                    row["steps"],
                    row["lam"],
                    row["strength"],
                    row["count"],
                    row["width"],
                    row["train_steps"],
                ]
                + [
                    f"{float(row[k]):.6f}"
                    for k in ["mse1_x1000", "mse2_x1000", "score"]
                ]
            )
        html += (
            "<details><summary>"
            + title
            + "</summary>"
            + tab(
                [
                    "配置",
                    "迭代",
                    "权重",
                    "强度",
                    "样本/类",
                    "宽度",
                    "训练步数",
                    "单视角",
                    "双视角",
                    "评分",
                ],
                vals,
            )
            + "</details>"
        )
    html += "<p>阶段三使用更密集的像素网格。保留 36 步、权重 600、先验强度 0.36，预热和求解中的像素累加项均乘以 (32 / 输入边长)²。64² 和 128² 分别乘以 1/4 和 1/16，报告的 MSE 仍为每像素平均值。更高输入分辨率也可能改变初始模板选择。</p>"
    html += '<details><summary>高分辨率数值检查与未完成的试跑</summary><p>前期探索中的 64² 试跑未按像素数折算，长凳原始相机双视角的关闭先验对照出现奇异矩阵。该次试跑未进入正式汇总。原版和加速版都复现了此错误。</p><p>实验副本按每个高斯的五个投影参数计算同一组矩阵，减少中间内存。抽样单次线性化与原实现最大绝对差小于 3×10⁻¹²。多步迭代会放大浮点差异，见 <a href="03_resolution/solver_check.csv">长凳样本对照</a> 与 <a href="03_resolution/numerical_check.csv">矩阵检查</a>。高分辨率结果使用加速版。原生评分在每个高分辨率配置抽查 252 条，32² 配置全量核对。所有配置都从重建状态逐条统一复评。</p></details>'
    html += '<h2 id="files">实验数据与图表</h2><p><a href="comparison.csv">联合求解汇总 CSV</a>　<a href="all_methods_eval32.csv">全部方法统一评分</a>　<a href="README.md">文件与复现说明</a></p>'
    for i, p in enumerate(stages):
        html += "<details><summary>" + labels[i] + "</summary><p>"
        for f, name in [
            ("config.json", "参数"),
            ("results.csv", "主实验"),
            ("assisted_results.csv", "模板对照"),
            ("summary.csv", "原生评分"),
            ("eval32/summary.csv", "统一评分"),
            ("checks.json", "数据检查"),
            ("figures/prior.png", "先验对照"),
            ("figures/ablations.png", "消融对照"),
            ("figures/main_1v.png", "单视角"),
            ("figures/main_2v.png", "双视角"),
            ("figures/unseen.png", "未训练类别"),
            ("figures/templates.png", "模板对照图"),
        ]:
            html += f'<a href="{p.as_posix()}/{f}">{name}</a>　'
        html += "</p></details>"
    html += "</main></html>"
    Path("index.html").write_text(html, encoding="utf-8")


if __name__ == "__main__":
    torch.set_num_threads(2)
    states = [load(p / "states.pt") for p in stages]
    for n in [1, 2]:
        grid(n, states)
    report_html()
