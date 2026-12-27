# 稀疏视角三维高斯重建中的生成先验

## 传统 Adam 与生成先验联合优化

[四页实验简报](experiments/examples/paired/report.pdf) · [40 页精选图集](experiments/examples/contrast/highlights.pdf) · [按条件看图](experiments/examples/contrast/) · [216 组数据](experiments/examples/contrast/group.csv)

| 实验问题 | 数据与图表 |
|---|---|
| 先验和求解器分别贡献多少？ | [配对降幅和置信区间](experiments/examples/paired/effects.csv) · [分组统计](experiments/examples/paired/summary.csv) · [独立复验](experiments/examples/paired/retest_summary.csv) |
| 目标复杂度、高斯数、训练和迭代步数怎样影响结果？ | [10 张均值图](experiments/examples/contrast/charts/) · [243 张对照图的逐行数据](experiments/examples/contrast/comparisons.csv) |
| 如何核对或复现结果？ | [主实验原始记录](experiments/examples/paired/samples.csv) · [补充记录](experiments/examples/contrast/extra.csv) · [复现与数据说明](experiments/examples/contrast/README.md) |

下载仓库后，在浏览器打开 `experiments/examples/contrast/index.html` 即可离线筛选。重新生成全套图表请运行 `python run_experiments.py contrast`。传统基线使用同一合成灰度渲染器、固定高斯数量和光度 Adam，未包含动态增密与剪枝。

运行 `python run_experiments.py paired`，在自行车、客机、楼阁上固定初始化，交叉比较纯光度 Adam、Adam 加去噪网络、阻尼 Gauss–Newton 和网络联合求解。三档目标细节与点数匹配、24 步更新时，联合方法相对 Adam 的单、双视角留出误差下降 24.5% 和 45.7%。固定求解器后，网络的作用随细节和视角变化。另附解析先验的独立复验。此组使用新测试种子和分辨率，请在组内比较。

![配对消融的误差降幅](experiments/examples/paired/figures/ablations.png)

## 早期实验

**[三类模型实验简报](experiments/examples/complex/README.md)** · [分组指标与耗时](experiments/examples/complex/summary.csv) · [逐样本数据](experiments/examples/complex/samples.csv) · [对照图集](experiments/examples/complex/figures/)

本分支新增 [自行车、飞机和建筑物的 12 / 48 / 96 / 192 点对照](experiments/README.md)。安装下方依赖后运行 `python run_experiments.py complex`，在输出目录打开 `index.html` 查看 72 次重建、交互模型和误差图。前期自行车试验和家具三阶段实验分别使用 `bike` 和 `stages`。每次运行都会在 `outputs/` 下新建独立目录。

![自行车、飞机和建筑物的四档点数重建对照](experiments/examples/complex/figures/overview.png)

**Observability-Aware Generative Priors for Sparse-View 3D Gaussian Reconstruction**

只看一张椅子的正面图，前后两条腿可能完全重合。怎样利用学到的形状规律补全深度，同时保留输入图里已经清楚的结构？

我们训练一个小型去噪网络，让它在每一步重建中建议如何移动高斯、调整形状。再用渲染器预测这一步会怎样改变输入视角的图像，联合求解一个既接近先验建议、又能减小图像误差的更新。

[算法原理与公式](docs/method.md) · [实验设计与完整结果](docs/results.md) · [复现与维护](docs/maintenance.md)

## 加入先验后，哪些地方变得更准确？

保持起点、残差求解器和 24 步更新不变，只切换去噪网络的几何建议。下图用一张输入图重建物体，再从另一台相机检查结果。对照左右两幅误差图，桌腿中部和置物架两侧的亮色区域明显缩小。

![单视角输入、留出视角真值，以及关闭和开启先验时的重建与绝对误差](results/figures/prior.png)

每类固定展示第一个测试物体。热图越亮，当前视角的像素误差越大。数字取该次重建在四个留出视角的平均误差。

## 主要结果

在椅子、桌子和置物架上训练，测试这三类的 36 个新物体。下表为四个未参与重建的视角上的像素均方误差（MSE × 1000，越低越好）。

| 重建方法 | 单视角输入 | 双视角输入 |
|---|---:|---:|
| 仅观测梯度 | 5.779 | 0.5737 |
| 观测梯度 + 直接先验 | 2.097 | 0.4392 |
| 观测梯度 + 软投影先验 | 1.214 | 0.0894 |
| 残差求解，关闭先验 | 5.710 | 0.3355 |
| **残差与先验联合求解** | **0.877** | **0.0131** |

**固定残差求解器，加入先验后**，单视角和双视角的平均误差分别下降 84.6% 和 96.1%。**固定先验的投影方式，改用残差联合更新后**，相对软投影的平均误差分别下降 27.8% 和 85.3%。

![三组配对实验中，36 个物体在单视角和双视角下的误差变化](results/figures/ablations.png)

每个色块代表一个物体。绿色表示误差下降，橙色表示上升。最后一行中，单视角下的四个退步样本都来自置物架。

| 实验问题 | 查看图片 |
|---|---|
| 五种方法分别在哪些部位产生误差？ | [单视角](results/figures/main_1v.png) · [双视角](results/figures/main_2v.png) |
| 先验能否用于训练时没见过的类别？ | [长凳和梯子](results/figures/unseen.png) |
| 额外提供同类平均形状会怎样？ | [模板对照](results/figures/templates.png) |

实验使用 12 个有固定顺序的高斯、已知正交相机和合成灰度图。整类留出的 24 个物体单独统计，双视角下联合求解相较软投影改善了梯子，长凳的误差却升高了。详见[实验结果](docs/results.md)。

## 快速运行

从仓库根目录运行，建议使用 Python 3.11。数据由代码生成，无需 GPU、外部数据集或预训练权重。

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m score_guidance
```

完整流程在两个 CPU 线程上通常需要几分钟。新结果写入 `outputs/`，可与 [参考汇总表](results/summary.csv) 对照。修改算法可从 [solver.py](score_guidance/solver.py) 的 `solve` 开始。
