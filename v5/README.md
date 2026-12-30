# V5 验证实验

## 先运行校准

在原服务器的 V4 仓库根目录运行。用 Git 更新，或把增量包中的 `v5/` 放到 `v4/` 旁边。依赖与 V4 相同。代码比对 V4 原始文件的哈希，建议使用提交 `a71c5ec` 对应的 V4 文件。

```bash
# 已设置 V4_DATA 或 V3_DATA 时直接沿用。如果 data 位于仓库旁，可执行下一行
# export V4_DATA="$(cd ../data && pwd)"
python -u v5/calibrate.py screen --gpus 2
```

单卡使用 `--gpus 1`。完成后发回仓库根目录的 **v5_calibration_screen_return.zip**。第一步到此结束。服务器保留 `results_v4/` 和 `results_v5_calibration/`。中断后执行原命令，已完成的权重会核验并跳过。请勿同时启动多个调度进程。

需要原 `results_v4/identity.json`、`split_17.npz`、`validation/sub-01/seed-17/A/` 至十人四组的验证权重 best.pt、done.json、history.json、validation_ranks.npz。需要训练 CLIP 和训练 EEG 或其均值缓存。缺权重时找回原服务器的验证目录。全量重训权重已经见过留出概念，禁止用于这一步。

## 这一步如何比较

每名被试的每个模型独立执行，冻结参数并关闭 dropout。先复核训练划分、训练统计和权重。原始第一名及 Top-1、Top-5 每条命中必须与 V4 一致，其他名次差异计入 done.json。保留 V4 原始九图均值中心，每个轮换位置独立构造 200 类候选。

- 每次将训练折 14,540 条同图平均 EEG 输入已冻结的编码器，对每个候选计算点积分数最高的 K 条训练预测的分数均值，得到该候选的参考偏置。
- 对验证查询计算 `校准分数 = 原始点积 − w × 参考偏置`。验证 EEG 只用于打分。校准不使用验证查询的预测分布、真值或类别频次，保留原始模板范数。
- 主对照固定为 D 组 `k1000_w0.5` 减同权重的 `raw`，系数直接作用于原始点积。K 取 100 和 1000，w 取 0.25、0.5、0.75、1，另含原始对照。八种校准全部列出。主参数是预设假设，未按各被试最高分挑选。
- 该阶段使用训练数据内部的验证折。模型检查点已由同一验证折选出，所得差值属于开发结果。V5 尚未运行正式测试。任何后续全量重训都应在训练集上重新估计偏置，并同时保留原始点积成绩。

先看 `screen_summary.json` 中 D 组的 `delta1_pp`、`delta5_pp` 和 `subjects_both_up`。两个差值分别表示同一个模型校准前后 Top-1 和 Top-5 的百分点变化。再看 `screen_grid.csv` 的全部组合、`screen_subjects.csv` 的逐被试变化、`screen_runs.csv` 的新增和丢失命中、`screen_classes.csv` 的逐类分布。每份 `predictions.npz` 含逐查询名次、首选类别和参考偏置。仅凭预测分布变均匀不能判定模型改善。

`top10_share_pct` 在校准汇总中按每个人每个种子的 2,000 条预测计算，再平均。`screen_pooled.csv` 和下方离线脚本按每个种子合并十人的 20,000 条预测后计算，二者的高频类别集合可能不同。

## 后续独立步骤

以下命令都可单独运行。第一轮无需连续执行。

| 目的 | 命令 | 输出 |
|---|---|---|
| 只分析已有 V4 验证 ZIP | `python v5/audit.py v4_expand_return.zip` | results_v5_audit 下逐种子、逐类 CSV |
| 检查训练重复残差和时间窗 | `python -u v5/noise.py --seed 17` | results_v5_noise/noise_seed_17.json |
| 同一配置复核五种子 | `python -u v5/calibrate.py expand --gpus 2` | v5_calibration_expand_return.zip |

五种子校准需原有 200 份 V4 验证权重，复用已完成的 40 项。含 seed 17 在内的总体结果和其余四个种子的逐种子结果都保留。种子之间留出概念可能重叠。

噪声诊断按训练折读取每张图的四次独立记录。每张图减去自身均值，统计残差在不同电极间的相关性、特征值及不同时间窗的重复一致性。重复一致性取四次测量分成两对的三种方式，去除跨图平均波形后，以两半内积除以两半平均能量。已平均的缓存缺少残差信息，脚本会列出缺文件的被试。这个诊断不改变训练数据，也不能单独证明数据是否曾经白化。

## 可选的编码器和损失消融

仅在需要单独研究训练策略时运行。每条命令会新增十项 seed 17 验证训练，需要 V4 D 权重与已核验的 EVA 缓存。结果与原始 D 组点积成绩配对，未叠加候选校准。

```bash
python -u v5/ablate.py multi --gpus 2
python -u v5/ablate.py smooth --gpus 2
python -u v5/ablate.py multi_smooth --gpus 2
python -u v5/ablate.py graph --gpus 2
```

- multi 把批内同一概念的图片都设为正例，最大化其合计概率，并使用双向损失。保留 D 原有的类别中心和 EVA 项。
- smooth 在标准化后、时空卷积前加入固定对称五点低通滤波器，系数为 [1,4,6,4,1]/16。multi_smooth 同时使用两项。
- graph 在 D 上单独加入单头残差图注意力，各条 EEG 独立构建 63 × 63 的注意力矩阵。它是本项目的图注意力消融，不代表作者原模型的复现结果。

每组产出 `v5_<组名>_return.zip`。断点、完整日志和权重保存在 `results_v5_ablations/<组名>/`。所有命令均止于验证。
