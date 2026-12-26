# 复现与维护

## 从哪里开始

从仓库根目录按 [README](../README.md) 安装依赖。参考环境为 Linux、Python 3.11.14、PyTorch 2.7.1、NumPy 2.2.6、Pillow 12.1.1。计算都在 CPU 上完成。Linux 上只需 CPU 版 PyTorch 时，可在安装 requirements 前运行 `python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu`。

| 要做的事 | 入口 |
|---|---|
| 检查渲染导数、联合更新方程、配对消融与参考数据汇总 | `python -m unittest discover -s tests -v` |
| 训练两个网络并运行主实验、模板对照、汇总和绘图 | `python -m score_guidance` |
| 完整运行后只重建汇总表和图片 | `python -m score_guidance.report` |

完整运行在本机两个 CPU 线程上用时约 203 秒。每次运行会覆盖 `outputs/` 中的同名结果。仓库中的 [results](../results) 保存基准，代码不会向其中写入。模型权重和绘图用的状态张量由运行生成，均留在本地。

## 沿执行顺序读代码

1. [入口](../score_guidance/__main__.py) 依次运行实验、汇总和绘图。
2. [物体生成](../score_guidance/families.py) 定义训练类别和留出类别。[场景](../score_guidance/scene.py) 定义椅子、相机、几何编码、渲染和解析导数。
3. [实验](../score_guidance/experiment.py) 的 `main` 固定数据划分，`initialize` 选模板并预热，`run` 遍历相机和方法，`measure` 计算指标。
4. [求解器](../score_guidance/solver.py) 的 `train` 训练噪声预测器，`linearize` 计算两个矩阵乘积，`project` 求解线性方程，`solve` 实现五种方法。
5. [报告](../score_guidance/report.py) 的 `summarize` 按物体配对统计，`figure` 读取相同的逐物体数据，调用 [绘图模块](../score_guidance/figures.py) 生成对照图。

## 复现图片

首次克隆先运行 `python -m score_guidance`。只重绘时需保留 `outputs/` 中的两份逐样本 CSV 以及 `states.pt` 和 `assisted_states.pt`，再运行 `python -m score_guidance.report`。脚本向 `outputs/figures/` 写入六张 PNG，已发布的版本在 [results/figures](../results/figures)。

| 图片 | 数据与比较 |
|---|---|
| `prior.png` | 固定单视角、同一求解器，比较关闭和开启先验 |
| `ablations.png` | 从主实验 CSV 计算三个训练类别共 36 个物体的配对结果 |
| `main_1v.png` 和 `main_2v.png` | 训练类别新物体，比较五种方法 |
| `unseen.png` | 完整留出长凳和梯子，只用训练类别的初始化模板 |
| `templates.png` | 相同物体、相机和网络，增加目标类别的初始化模板 |

绘图时用 32 × 32 原始分辨率重算每个展示样本的四视角 MSE，与对应 CSV 比对。若数值不一致，先检查状态文件和 CSV 是否来自同一次运行。热图按绝对误差的平方根映射到颜色，所有图片共用 0 到 1 的范围。

## 核对实验数据

[主实验](../results/results.csv) 有 2,160 行，[模板对照](../results/assisted_results.csv) 有 864 行，均不计表头。每个物体有两组相机、两种输入张数。每组设置记录预热起点和两个无网络方法各一次，另有三个带网络的方法各两个种子，共 9 行。模板对照复用主实验中的 24 个留出物体。

| 字段 | 含义 |
|---|---|
| `family`, `id` | 两列共同标识一个物体，编号在各类内从 0 开始 |
| `rig`, `views` | 相机配置和输入图数量 |
| `start` | 选中的初始模板类别 |
| `method`, `seed` | 方法名和网络种子。方法值 `start` 指预热结果，种子值 `shared` 表示与网络无关 |
| `input_mse`, `held_mse` | 输入图与留出图的像素均方误差，CSV 保留原始单位，文章表格乘以 1000 |
| `chamfer` | 高斯中心双向平均最近邻欧氏距离，未平方 |

[汇总表](../results/summary.csv) 的 `main` 与 `assisted` 分开统计。`seen` 汇总三个训练类别的新物体。`wins_over_*` 统计联合求解在该指标上严格优于指定方法的物体数。先在物体内平均相机和适用的种子，再比较胜负。

## 修改后的检查

先运行快速测试，再跑完整实验。相同环境下可用 `diff -u results/summary.csv outputs/summary.csv` 核对。更换数值库或硬件时可能出现浮点差异，应结合分组均值和逐样本结果判断。

新增方法时同步检查 `experiment.py` 的方法列表和种子规则、`report.py` 中每组记录数、`figures.py` 中方法名与绘图列数，以及 [测试](../tests/test_reconstruction.py) 中的表头和列索引。改变高斯数量或顺序需要同步修改生成器、输入维度与归一化，并重新训练网络。比较新算法时保持原数据划分与相机不变，另存实验结果。

[算法说明](method.md) · [分类结果](results.md) · [返回首页](../README.md)
