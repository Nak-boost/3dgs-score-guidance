"""Optional bookmarked picture book. Run with PyMuPDF installed in the paired output."""

from pathlib import Path
import pymupdf as pdf

ROOT = Path("contrast")
CATS = ("bicycle", "airplane", "building")
NAMES = {"bicycle": "自行车", "airplane": "客机", "building": "楼阁"}
TIERS = (12, 48, 96)


def chapters():
    yield (
        "模型类别与细节",
        [(f"models/v2_n{n}_k24", f"三类模型 · {n} 点 · 双视角") for n in TIERS]
        + [("charts/matched", "三档点数均值")],
    )
    for folder, title in [
        ("budget", "固定目标，更换高斯数"),
        ("complexity", "固定预算，更换目标复杂度"),
    ]:
        yield (
            title,
            [
                (f"{folder}/{cat}_v{v}", f"{NAMES[cat]} · {v} 个视角")
                for cat, v in zip(CATS, (1, 2, 2))
            ]
            + [("charts/" + folder, "全组均值")],
        )
    yield (
        "网络训练轮数",
        sum(
            (
                [
                    (
                        f"epochs/{cat}_v{v}_n{n}_k24",
                        f"{NAMES[cat]} · {n} 点 · {v} 个视角",
                    )
                    for v in (1, 2)
                ]
                + [(f"charts/epochs_{n}", f"{n} 点均值")]
                for cat, n in zip(CATS, TIERS)
            ),
            [],
        ),
    )
    yield (
        "重建迭代步数",
        sum(
            (
                [
                    (f"steps/{cat}_v2_n{n}_e200", f"{NAMES[cat]} · {n} 点 · 双视角"),
                    (f"charts/steps_{n}", f"{n} 点均值"),
                ]
                for cat, n in zip(CATS, TIERS)
            ),
            [],
        ),
    )
    yield (
        "输入视角数量",
        [(f"views/{cat}_n48_k24", f"{NAMES[cat]} · 48 点") for cat in CATS],
    )
    yield (
        "输入噪声",
        [(f"noise/{cat}_v2_k24", f"{NAMES[cat]} · 双视角") for cat in CATS]
        + [("charts/noise", "噪声条件均值")],
    )
    yield (
        "同一模型的四台留出相机",
        [(f"camera/{cat}_v2_n96", f"{NAMES[cat]} · 96 点") for cat in CATS],
    )
    yield (
        "不同测试实例",
        [(f"sample/{cat}_v1_n48_s4", f"{NAMES[cat]} · 样本 04 至 06") for cat in CATS],
    )


def main():
    doc = pdf.open()
    toc = []
    for chapter, pages in chapters():
        toc.append([1, chapter, len(doc) + 1])
        for stem, title in pages:
            file = ROOT / (stem + ".png")
            pic = pdf.Pixmap(str(file))
            page = doc.new_page(width=pic.width / 2, height=pic.height / 2)
            page.insert_image(page.rect, filename=str(file))
            toc.append([2, title, len(doc)])
    doc.set_toc(toc)
    doc.set_metadata(dict(title="传统 Adam 与生成先验联合优化 · 三维高斯重建实验图集"))
    doc.save(ROOT / "highlights.pdf", garbage=3, deflate=True)
    with pdf.open(ROOT / "highlights.pdf") as check:
        assert len(check) == len(doc)
        assert check.get_toc() == toc
        print(len(check), "pages", len(toc), "bookmarks")


if __name__ == "__main__":
    main()
