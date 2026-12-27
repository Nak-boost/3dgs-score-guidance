# 传统 Adam 与先验联合优化对照图集

[精选 40 页 PDF](highlights.pdf) · [216 组均值](group.csv) · [720 行图像索引](comparisons.csv) · [四页消融简报](../paired/report.pdf)

下载仓库后在浏览器打开本目录的 `index.html`，可按模型、视角数、重建高斯数、训练轮数和迭代步数筛选。直接浏览 GitHub 时可从下表选图。

| 对比条件 | 图片目录 | 示例 |
|---|---|---|
| 自行车、客机和楼阁 | [18 张](models/) | [双视角、48 点](models/v2_n48_k24.png) |
| 固定目标 96 点，改变重建预算 | [6 张](budget/) | [楼阁](budget/building_v2.png) |
| 固定预算 48 点，改变目标复杂度 | [6 张](complexity/) | [客机](complexity/airplane_v1.png) |
| 先验训练 8、50、200 轮 | [54 张](epochs/) | [自行车](epochs/bicycle_v1_n12_k24.png) |
| 重建 6、12、24 步 | [54 张](steps/) | [楼阁](steps/building_v2_n48_e200.png) |
| 单、双视角输入 | [27 张](views/) | [客机](views/airplane_n48_k24.png) |
| 观测噪声标准差 0、0.03、0.08 | [18 张](noise/) | [自行车](noise/bicycle_v2_k24.png) |
| 目标和预算同步变化 | [6 张](matched/) | [楼阁](matched/building_v1.png) |
| 四个留出相机 | [18 张](camera/) | [楼阁](camera/building_v2_n96.png) |
| 六个测试样本 | [36 张](sample/) | [客机](sample/airplane_v1_n48_s4.png) |
| 全组均值 | [10 张](charts/) | [观测噪声](charts/noise.png) |

![双视角下的三类模型对照](models/v2_n48_k24.png)

## 核对数据

图上数字对应单个样本、单个留出相机和网络种子 0。分组表对同类 6 个样本、4 个留出视角取均值，联合方法还平均两个网络种子。MSE 均乘 1000，越小越好。降幅为正表示联合方法误差更低。

1. 从 [group.csv](group.csv) 按类别、目标点数、预算、输入视角数、网络训练轮数、重建步数和噪声水平查询。传统 Adam 无需训练先验，在不同训练轮数中共享同一基准。
2. 在 [comparisons.csv](comparisons.csv) 用文件名和行号定位图像。`image` 列对应单个画面，`group` 列对应组均值。同一结果会出现在多个主题中。
3. [主实验](../paired/samples.csv) 的 5,292 条记录与 [补充实验](extra.csv) 的 1,512 条记录共同提供原始数据。主实验包含其他消融方法，合并时将主表未设的 `noise_pct` 视为 0。独立复验使用另一批物体，[单列统计](../paired/retest_summary.csv)。

## 复现

在仓库根目录安装 `requirements.txt`，运行 `python run_experiments.py contrast`。配置见 [config.json](../paired/config.json)，噪声水平与随机种子见 [补充脚本](../../contrast_extra.py)。详见[读图与字段说明](../../contrast.md)。训练权重和中间状态仅保存在运行目录中。

40 页 PDF 是可选导出。在已生成结果且含 `contrast/` 的运行目录下，使用安装了 PyMuPDF 的 Python 运行 `../../experiments/contrast_book.py`。
