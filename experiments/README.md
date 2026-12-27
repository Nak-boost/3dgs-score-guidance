# 高斯重建实验与复现

| 目标 | 从仓库根目录运行 | 已保存的结果 |
|---|---|---|
| 分离生成先验和 GN 求解器的贡献 | `python run_experiments.py paired` | [消融、独立复验与数据字典](examples/paired/) |
| 补充训练轮数和观测噪声，生成完整的传统与创新方法图集 | `python run_experiments.py contrast` | [图集目录与配对数据](examples/contrast/) |

`contrast` 已包含 `paired`，完整复现只需运行前者。下文的早期实验采用不同的测试集和分辨率，请在同一实验内比较方法。

各项实验都在 CPU 上运行，数据由代码生成。无需额外数据集或预训练权重。使用 Python 3.13.5、PyTorch 2.7.1、NumPy 2.2.6 和 Pillow 12.1.1 在 Windows 11 x64 上验证。

## 从仓库根目录运行

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe run_experiments.py complex
.\.venv\Scripts\python.exe run_experiments.py bike
.\.venv\Scripts\python.exe run_experiments.py stages
```

最后三条命令相互独立，可任选一条。若需固定 Windows x64 CPython 3.13 的间接依赖，用 requirements-win-py313.lock 替代 requirements.txt。绘图默认寻找微软雅黑、Noto Sans CJK 或苹方。其他环境可将 CJK_FONT 指向中文字体文件。

每次运行在 outputs 中新建带时间戳的目录。执行结束后打开其中的 index.html。保留同级文件即可使用表格和图片链接。原项目的 python -m score_guidance 入口仍然有效。

## 三类物体、四档点数

使用 complex 入口。默认三个进程并行，每类一个进程，每个进程两个 CPU 线程。内存有限时可在命令末尾添加 `--workers 1`。同一类别在 12、48、96、192 个高斯下共用三件独立测试物体的两张 80 × 80 合成观测图。测试目标始终由 192 个高斯构成。自行车包括轮圈、辐条与传动部件，客机包含后掠翼、发动机与尾翼，建筑为三层楼阁。

每组用 512 件合成几何训练两个独立去噪器，随机种子为 0 和 1，每次 1600 步。重建从本组训练均值开始，预热 4 步，再做 24 步联合更新。四个留出视角均按 192 × 192 评分。下表是留出 MSE × 1000，越小越好。每个物体先平均相机和种子，再平均三个物体。

| 类别 | 12 点 | 48 点 | 96 点 | 192 点 | 12 到 192 的降幅 |
|---|---:|---:|---:|---:|---:|
| 自行车 | 15.386 | 4.371 | 3.089 | 2.229 | 85.5% |
| 飞机 | 11.943 | 5.027 | 1.925 | 0.403 | 96.6% |
| 建筑物 | 50.955 | 28.576 | 8.115 | 1.520 | 97.0% |

改变点数也改变了部件模板的精细度以及网络的输入输出维度。192 点配置与目标布局一致。每类只有三个测试实例，结果仅说明这组受控合成任务。下方早期自行车试验的真值为 96 点，两轮数字不可直接对比。

- [总览图](examples/complex/figures/overview.png) 展示固定样本 01、种子 0 的补充视角，补充视角不计入评分。
- [分组汇总](examples/complex/summary.csv) 包含三件物体间的样本标准差和耗时。solve_s_per_batch_with_warmup 是三个物体整批重建的平均用时，含预热，不含训练与绘图。
- [逐样本数据](examples/complex/samples.csv) 的 sample 为 0、1、2，对应图中的 01、02、03。held_1 到 held_4 按 config.json 中的顺序记录各视角 MSE × 1000。组内的时间列按批次记录，不应按样本相加。
- 完整输出目录中，figures 按类别、样本、种子保存 18 张对照图。data/类别/inputs.pt 保存观测和真值。各 n* 目录含训练集 train.pt 和初始化 init.pt，seed0 与 seed1 分别保留 model.pt、loss.csv、states.pt 和 scores.csv。交互页 index.html 支持切换类别、样本和模型种子。

## 早期自行车试验

使用 512 辆合成自行车分别训练三个去噪器。每次用两张 80 × 80 输入图重建同一组 3 辆新车。比较 12、48 和 96 个高斯在 4 个留出视角、192 × 192 下的平均误差。三档各训练 1600 步，预热 4 步，重建 24 步。高斯增多时采用 Cholesky 求解并逐次检查残差。页面允许拖动旋转并显示中心。

目标由 96 个高斯构成，三档使用不同精细度的模板。点数、模板和训练维度同时发生变化，不能将差异完全归因于点数。每个模型仅一个训练种子，结论限于这次小规模合成试验。

| 高斯数 | 留出 MSE × 1000 | 三个样本求解用时 |
|---:|---:|---:|
| 12 | 14.063 | 0.40 秒 |
| 48 | 4.098 | 2.79 秒 |
| 96 | 1.161 | 9.65 秒 |

results/inputs.pt 保存真值、输入、留出图与相机。results/n12、n48、n96 分别保存 train.pt、model.pt 和 states.pt。逐样本数据见 results/scores.csv，比较图为 comparison.png。用时为本机记录，不含训练和绘图。

## 三阶段试验

启动器先生成 00_baseline，再依次完成以下步骤。

1. 01_solver 在 24 个独立验证物体上筛选 10 组参数。评分取单、双视角留出 MSE 的几何平均值。分数在最低值的 105% 以内时，优先选步数少的配置。
2. 02_training 将每类样本增至 1024 个，训练宽度 192、256、384 的网络。保留 1600 和 5000 步检查点，在两个加宽并训练至 5000 步的候选中按验证分数选择。
3. 03_resolution 在 r64 和 r128 复用阶段二模型，输入改为 64² 和 128²。像素求和项分别乘 1/4 和 1/16，包括预热。原始 64² 未缩放的试跑在长凳上遇到奇异矩阵，未纳入汇总。check_highres.py 会检查该案例并记录状态，失败的诊断记录不属于正式实验。

每个正式配置含主实验 2160 行、同类模板对照 864 行及 6 张图。results.csv 和 assisted_results.csv 记录原始指标，summary.csv 按物体汇总。train.pt 和 test_inputs.pt 是训练几何与测试输入，model_0.pt、model_1.pt 是权重，states.pt 和 assisted_states.pt 是重建状态。validation.csv、trials/ 和 selection.json 记录筛选、训练和入选配置。

比较各阶段时使用 eval32/ 内统一渲染的指标。comparison.csv 仅列联合求解，all_methods_eval32.csv 含全部方法。seen 为椅子、桌子和置物架的 36 个新物体，另有长凳、梯子各 12 个。先前探索曾查看测试集，正式筛选使用独立验证集。高分辨率优化会改变浮点求和次序，跨平台结果可能略有差异。

本次存档的三个训练类别统一评分如下。两列均为留出 MSE × 1000，越低越好。

| 配置 | 单视角 | 双视角 |
|---|---:|---:|
| 基线 | 0.87679 | 0.013149 |
| 参数筛选 | 0.39496 | 0.003917 |
| 训练配置 | 0.11492 | 0.001290 |
| 64² | 0.11488 | 0.001286 |
| 128² | 0.11488 | 0.001286 |

仓库的 experiments/examples/ 附有示例 CSV 和对比图。每次重新运行都会根据本次数据生成新的报告。
