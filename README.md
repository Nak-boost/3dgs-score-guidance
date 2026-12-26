# 稀疏视角三维高斯重建中的生成先验

**Observability-Aware Generative Priors for Sparse-View 3D Gaussian Reconstruction**

只看一张椅子的正面图，前后两条腿可能完全重合。怎样利用学到的形状规律补全深度，同时保留输入图里已经清楚的结构？

我们训练一个小型去噪网络，让它在每一步重建中建议如何移动高斯、调整形状。再用渲染器预测这一步会怎样改变输入视角的图像，联合求解一个既接近先验建议、又能减小图像误差的更新。

[算法原理与公式](docs/method.md) · [实验设计与完整结果](docs/results.md) · [复现与维护](docs/maintenance.md) · [对比图](results/comparison.png)

## 主要结果

在椅子、桌子和置物架上训练，测试这三类的 36 个新物体。下表为四个未参与重建的视角上的像素均方误差（MSE × 1000，越低越好）。

| 重建方法 | 单视角输入 | 双视角输入 |
|---|---:|---:|
| 仅观测梯度 | 5.779 | 0.5737 |
| 观测梯度 + 直接先验 | 2.097 | 0.4392 |
| 观测梯度 + 软投影先验 | 1.214 | 0.0894 |
| 残差求解，关闭先验 | 5.710 | 0.3355 |
| **残差与先验联合求解** | **0.877** | **0.0131** |

相较于软投影，联合求解的平均误差分别下降 **27.8%** 和 **85.3%**。在整类留出的 24 个物体上，双视角梯子的误差下降，长凳的误差上升。实验限于固定 12 个高斯、已知正交相机和合成灰度图。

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
