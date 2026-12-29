# V4 · THINGS-EEG2 被试内零样本分类

## 先跑 A/B，发回一个压缩包

在原 Linux 服务器的 `things-eeg2-v3` 仓库根目录执行。沿用 V3 的 CUDA 版 PyTorch 和 NumPy 环境。两张卡各跑五名被试，单卡把 `--gpus 2` 改为 `--gpus 1`。第一轮无需联网下载权重、安装 OpenCLIP 或准备测试 EEG。

```bash
git pull --ff-only
# 已有 V3_DATA 或仓库内有 data 时可以跳过下一行。其他路径请改成实际数据目录。
export V4_DATA="$(cd ../data && pwd)"
python v4/check.py && python -u v4/pipeline.py screen --gpus 2
```

数据目录按 `V4_DATA`、`V3_DATA`、仓库内 `data/` 的顺序查找。目录内应有 `dnn_feature/clip_feature_maps_training.npy` 和 `Preprocessed_data_250Hz/sub-01/preprocessed_eeg_training.npy` 至 `sub-10`，已有匹配的 `averages/` 缓存也可。来源和校验值见 [数据准备代码](../code/autodl_setup.py)。

**第一轮结束后只回传仓库根目录的 `v4_screen_return.zip`。** 服务器保留 `results_v3/`、`results_v4/` 和数据。回传包不含权重，最终提交作业时需要另外收集权重。中断后在原目录重跑同一命令，每五轮保存训练断点。一次只启动一个调度程序。

- `screen` 用种子 17，十人各跑 A、B，共 20 个验证任务。若保留了同仓库下的 V3 结果，会检查代码、配置、划分、标准化参数和权重，复算验证指标一致才复用 A。缺少旧权重时重跑 A。校验发现旧权重损坏时应先检查原文件。
- `screen_summary.json` 中 `paired.B-A.mean_pp` 依次给出 Top-1、Top-5 的百分点差。`subjects_up` 给出各项提升人数，`both_improved` 给出两项同时提升人数。单种子只用于初筛，`allow_refit=false` 符合预期。
- `screen_changes.csv` 按被试列出 2,000 条同一验证查询中新增和丢失的命中数。比如新增 30、丢失 20，净增 10 条，对应 0.5 个百分点。排名原始记录在 `validation_ranks.npz` 中。`screen_runs.csv` 记录来源、最佳轮次、参数量、训练用时和峰值显存，复用 A 时用时沿用原训练记录。

## 检验两个假设

A 沿用 V3 的纯图像对照。对每条 EEG，批内只有对应的单张图是正例。正式任务却按类别中心分类。每个训练概念有十张图，第一轮训练折有 14,540 张图。给定一个样本，满批随机抽取其余 999 张，至少出现一张同类图的概率为 `1 − C(14530,999) / C(14539,999) ≈ 47.3%`。这解释了为什么值得检验类别监督，并不能直接预测准确率。

| 组别 | 单图双向 InfoNCE | 九图类别中心交叉熵 | EVA 图像关系蒸馏 |
| --- | --- | --- | --- |
| A 对照 | 1 | 0 | 0 |
| B | 1 | 0.1 | 0 |
| C | 1 | 0 | 0.1 |
| D 主模型 | 1 | 0.1 | 0.1 |

1. **同类图像能否帮助泛化到新概念？** [ProtoEEG 预印本](https://arxiv.org/abs/2610.33065)在 EEG 视觉解码中结合可学习原型和实例监督。V4 借鉴两层监督，具体采用[原型网络](https://arxiv.org/abs/1703.05175)的均值思路。训练查询对应第 j 张图时，每个训练类别都排除第 j 张，用其余九张原始 CLIP 向量的均值打分。这样正确类的中心不会包含查询图本身。验证阶段只使用验证折内的九图中心。
2. **冻结的视觉模型能否提供图像间的相似性信息？** [NICE 附录表 5](https://arxiv.org/pdf/2308.13234#page=14)研究了更换图像编码器。[MindEye 的 SoftCLIP](https://arxiv.org/pdf/2305.18274#page=4)用图像相似度提供软标签，原工作面向 fMRI。V4 仅在训练折内，让 EEG 对批内 CLIP 图像的相似度分布拟合冻结 EVA02-L/14 的图像间分布。两边都排除自身配对，再算 KL 散度，避免重复强调已有的单图正例。

四组使用相同 EEG 编码器、初始化种子和采样顺序。B−A、C−A 分别检验两项改动，D−B、D−C 检验叠加后的作用。排除自身、两个 0.1 权重和以下重训条件都是本项目的实验选择。文献不保证该组合在本作业下提升。

## 第二轮再准备 EVA 并补跑 C/D

仅提取特征时需要额外依赖。使用配有匹配版本 torch 和 torchvision 的环境。也可以在单独环境提取，随后切回原 V3 环境训练。每套数据只需提取一次。

```bash
python -m pip install -r v4/requirements-eva.txt
python -u v4/teacher.py --device cuda --batch 64
python -u v4/pipeline.py screen-all --gpus 2
```

提取脚本自动下载并校验约 1.63 GB 的两个文件。服务器无法访问 Hugging Face 时，可将[图像压缩包](https://huggingface.co/datasets/LidongYang/EEG_Image_decode/resolve/dbe34bb2407164f70883c661c76664f0d596e522/images_set.tar.gz)和 [EVA 权重](https://huggingface.co/timm/eva02_large_patch14_clip_224.merged2b_s4b_b131k/resolve/bf4190eb65dd5204ffb03e980108beb1200e0873/open_clip_model.safetensors)原样放在数据目录的 `v4_teacher/` 下，保留原文件名，无需解压。可选用 `python v4/teacher.py --device cuda --smoke` 先验证六张图。

脚本只读取 [训练清单](../v3/assets/train.csv) 中的 16,540 张 JPEG，按清单行号保存 `eva_train.npy` 和 `eva_train.json`。每十个批次保存进度，断点续跑时保持环境和批量不变。验证划分完成后只将训练折对应的特征传给损失函数。`screen-all` 会复用已完成的 A/B，完成后回传 `v4_screen-all_return.zip`。

## 完整验证、重训与正式评测

按阶段分别执行。先看完整验证的配对差值和波动。禁止用测试 EEG 决定超参数、训练轮次或主模型。

```bash
python -u v4/pipeline.py expand --gpus 2
# expand_summary.json 中 allow_refit 为 true 才能继续
python -u v4/pipeline.py refit --gpus 2
# 检查冻结记录后进行正式评测
python -u v4/pipeline.py test --gpus 2
```

- `expand` 累计完成四组 × 十人 × 五个固定种子（17、29、43、71、101）的 200 个验证任务。各被试独立训练。每个种子按概念留出 200 类，用 1,454 类拟合，十轮轮换查询。选验证交叉熵最低的最早轮次，最多 200 轮，耐心值 20。配置见 [config.json](config.json)。
- `refit` 仅在 D 相对 A 的五种子、十人总体均值两项都提高时开放。按每次验证锁定的轮次，在 1,654 类上各自从头训练并冻结权重。若未通过，保留所有验证结果，分析失败原因。
- `test` 需要正式测试 EEG 或对应缓存以及原始 `dnn_feature/center_clip.npy`。保留 63 通道、0–1 秒、250 Hz，训练同图平均 4 次，正式测试同图平均 80 次。只用 EEG 编码后的单位向量与固定 200 个原始中心点积，保留中心范数。推理无需 EVA、文本或测试图片。
- `test_summary.json` 先在被试内平均五个种子，再对十人等权平均并给出被试间标准差。`test_subjects.csv` 提供每人的种子波动。只有正式均值同时严格超过 Top-1 15.6% 和 Top-5 42.8% 才记为达标。各阶段均生成独立的 `v4_<阶段>_return.zip`。
