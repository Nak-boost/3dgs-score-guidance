# 生成先验与数学优化的配对实验

[四页简报](report.pdf) · [消融对比图](figures/ablations.png) · [重建图集](figures/) · [实验配置](config.json)

| 数据层次 | 文件 |
|---|---|
| 网络与学习率 | [训练曲线](training.csv) · [独立验证](validation.csv) |
| 主实验与解析先验探索 | [逐样本](samples.csv) · [种子均值](objects.csv) · [分组统计](summary.csv) · [配对效应](effects.csv) |
| 更换测试种子的复验 | [逐样本](retest.csv) · [分组统计](retest_summary.csv) · [配对效应](retest_effects.csv) |

打开 index.html 浏览简报和全部原图。浏览器打印为 A4 可导出前四页。报告叙述针对提交时的固定协议与实测值，修改协议后请同步复核文字。原始输出中的 data、runs、analytic、retest 保存权重、训练日志与各步重建状态。轻量分享包省略这些可重新生成的二进制文件。

## 复现

在 3dgs-score-guidance 仓库根目录或分享包的 source 目录运行，需中文字体。使用 Python 3.13.5 和 requirements.txt 中的版本。单独指定 --workers 1 可以限制并发。

```powershell
python -m pip install -r requirements.txt
python run_experiments.py paired
```

脚本在 outputs 下新建时间戳目录，依次训练、验证和重建、补充解析先验、独立复验、生成 CSV / PNG / HTML。PDF 可用浏览器打印。采用 CPU 双精度渲染，网络用单精度。并发、CPU 与软件版本会影响耗时和浮点细节。提交版主实验和解析补充有部分并发，复验单独运行。

## 实验数据

- samples.csv 共 5292 行，含主对照和主集探索的解析先验。retest.csv 共 1080 行，单列新物体复验。每行是一个方法、物体、先验检查点、种子与重建迭代的观测值。多个检查点来自同一轨迹，不能当作独立样本。
- category 为 bicycle 自行车、airplane 客机或 building 楼阁。target 为目标模板点数，n 为重建点数。二者取 12、48、96。相同类别、相同数据拆分的 sample 1–6 在不同条件中配对。views 取 config.json 中前 1 或 2 台输入相机。四个留出角度均未参与优化。
- method 中 adam 为纯光度 Adam，adam_prior 为光度 Adam 加网络位移，gn 仅用阻尼 Gauss–Newton，joint 为网络先验与 GN 联合求解，gaussian 为解析先验与 GN 联合求解，adam_gauss 直接给 Adam 加解析位移，projected 给 Adam 加投影后的解析位移。先验在每一步由各自当前状态计算。
- epoch 是网络训练轮数，seed 为网络种子。无网络时为 0 和 −1。step 为累计重建步数，6、12 是同一条 24 步轨迹的中间状态。额外的 Adam 96 步仅在主集执行。
- mse、fit、cam1–4 依次为四个留出视角平均、输入视角平均、各留出视角的 MSE × 1000。psnr 为 10 log10(1000/mse)，峰值 1。center 是对应高斯中心的平均欧氏距离，单位为场景长度，模板不匹配时留空。batch_s 是 6 个物体整批迭代用时，不含评估与模型构建，同行重复项不能相加。
- objects.csv 先对同一物体取种子均值，seeds 表示实际运行的轨迹数。summary.csv 和 retest_summary.csv 再按每类 6 件物体等权汇总，mse_sd 为样本标准差。报告按各类别、指定的点数条件等权平均。training.csv 为逐轮预测噪声损失及累计训练秒数，validation.csv 为独立学习率验证。
- effects.csv 与 retest_effects.csv 只取第 24 步，网络固定 200 轮。target 与 n 同为 0 指所有匹配条件等权平均（主集三档，复验两档）。drop 为 before − after，drop_pct 为相对基准均值的降幅百分数。wins 为逐编号误差下降数，ci025、ci975 为绝对降幅 95% 配对 bootstrap 区间，按类别分层、同编号跨档同步重采样，未作多重检验校正。
- figures/view_T_N_V.png 和 test_T_N_V.png 分别对应主集和复验，T、N、V 分别为目标点数、重建预算和输入视角数。样本 01，相机 3，神经网络使用种子 0。曲线图为 curves.png。
