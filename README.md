# THINGS-EEG2 · 200 类零样本视觉解码

## V5 候选偏置校准

已有 V4 的十名被试和四组验证权重时，在原仓库根目录执行下面一条命令。无需重新训练或提取 EVA。

```bash
python -u v5/calibrate.py screen --gpus 2
```

第一轮回传 `v5_calibration_screen_return.zip`。所需文件、偏置计算方法和单独运行的后续消融见 [V5 运行说明](v5/README.md)。

## V4 原始实验

请先看 [V4 运行说明](v4/README.md)。在已有 V3 仓库根目录更新代码，沿用原来的数据路径和 PyTorch 环境。若新开终端且数据位于仓库旁边的 `data`，先执行 `export V4_DATA="$(cd ../data && pwd)"`。

```bash
git pull --ff-only
python v4/check.py && python -u v4/pipeline.py screen --gpus 2
```

第一轮只对比 A/B，暂时无需下载新模型。完成后回传 `v4_screen_return.zip`，保留 `results_v3/` 和 `results_v4/`。下方是上一版 V3 的独立运行步骤。

## V3 历史实验

在同一时空卷积编码器上对比四组设置，分别检验训练期类别文本监督和随机通道遮蔽。推理时用 EEG 表征与固定的 NICE 图像类别中心打分。仓库包含运行代码、配置、训练图像文件名和类别映射、冻结的 CLIP 类别文本向量及核验记录。原始 EEG、照片、正式图像特征、模型权重和实验结果均需另行准备或生成。

## 第一步，克隆并自检

沿用上一次实验的 Linux 服务器、CUDA 版 PyTorch 和 NumPy 环境，常规运行无需安装 CLIP。代码已在 Python 3.9、PyTorch 2.2.2 CPU、NumPy 1.26.4 上完成合成数据自检。

在上次包含 `data` 的工程目录里运行以下命令。最后一行只做 CPU 自检，不启动训练。

```bash
export V3_DATA="$PWD/data"
git clone https://github.com/4yuanWu/things-eeg2-v3.git
cd things-eeg2-v3
python v3/check.py
```

训练需要 `$V3_DATA/dnn_feature/clip_feature_maps_training.npy` 和 `$V3_DATA/Preprocessed_data_250Hz/sub-01/preprocessed_eeg_training.npy` 至 `sub-10` 的训练文件，或对应的 `averages/` 缓存。正式评测阶段另外需要 `dnn_feature/center_clip.npy` 和测试 EEG 或其缓存。文件来源见 [NICE-EEG](https://github.com/eeyhsong/NICE-EEG) 和 [EEG_Image_decode](https://huggingface.co/datasets/LidongYang/EEG_Image_decode)，固定版本和校验值见 [code/autodl_setup.py](code/autodl_setup.py)。

## 第二步，只跑第一轮验证

自检只使用合成 EEG 与临时文件。看到最后一行“V3 CPU 自检全部通过”后，准备好训练时再执行下面的命令。请先确认新目录所在磁盘可用空间至少 5 GB，若十人训练均值缓存尚未建立，原数据盘另需约 11 GB。推荐在 tmux 会话中执行。

```bash
python -u v3/pipeline.py screen --gpus 2
```

两张卡在同一台机器上使用，分别处理被试 1–5 和 6–10。单卡改用 `--gpus 1`。首次只运行种子 17、十名被试、四组共 40 个验证任务。**先发回 v3_screen_return.zip 即可**，保留服务器上的 results_v3 文件夹和权重。screen 阶段显示“允许全量重训 False”符合预期。中断后在相同目录重新执行相同命令，不要并发启动两个调度程序。每五轮保存断点，已完成的任务会校验后跳过。

若下次登录时已经进入 things-eeg2-v3 目录，可用 `export V3_DATA="$(cd ../data && pwd)"`。数据在其他位置时把环境变量设为实际的 data 目录绝对路径。若在本地原工程根目录直接运行 v3 脚本，默认查找该工程的 data。

## 后续阶段逐项执行

第一阶段确认运行正常后再执行 `python -u v3/pipeline.py expand --gpus 2`。复用种子 17 的结果，补齐 29、43、71、101 四个种子。发回 v3_expand_return.zip。训练期间不会访问正式测试 EEG 或中心。

A 为纯图像对照，B 加入文本，C 加入通道遮蔽，D 同时开启两项。每名被试、每个种子独立训练，四组共享同一整类验证划分。训练折为 1,454 类，验证为 200 类。每类十张图片轮流用一张 EEG 做查询，其余九张图的均值作候选中心。用十轮平均验证交叉熵选择最优轮次。所有组使用相同的 Adam、真实批量 1,000 和早停策略。D 为预先指定主模型。

仅当完整验证中 D 相对 A 的两项均值都提高，才运行 `python -u v3/pipeline.py refit --gpus 2`。该阶段锁定各个任务的轮次，在 1,654 个训练类上从头重训，重新计算标准化统计量。程序会拒绝缺少完整结果或未满足条件的重训。四组所有 200 份重训权重完成后写入 frozen.json。

确认冻结后单独运行 `python -u v3/pipeline.py test --gpus 2`。该阶段使用正式测试 EEG 同图 80 次平均和固定的 center_clip.npy。已完成的评测校验通过后直接复用，不根据结果调整配置。发回 v3_test_return.zip。各阶段回传包有逐被试和逐种子指标、时间、显存、配置、环境、训练历史和对应的结果源数据。正式阶段保留相似度矩阵。回传包省略模型权重，提交作业还需要单独备份 results_v3 下全部 best.pt，保留原路径。请勿提前释放实例或删除存储。

## 文本特征核验与可选重建

v3/assets/train.csv 来自教学 SQLite 的 train 记录，含训练行号、原始文件名、概念 ID、文本行号和提示词。按 [NICE 特征提取脚本](https://github.com/eeyhsong/NICE-EEG/blob/main/dnn_feature_extraction/obtain_feature_maps_clip.py) 的路径排序规则检查全部 16,540 行，未取得另一份独立的正式文件名清单。另对均匀抽样和编号词义覆盖的 102 张训练 JPEG 重算图像向量，在原 16,540 个训练向量中核对最近邻行号。v3/assets/audit.json 保存逐项结果、耗时与文件摘要。抽查无法排除其余行存在个别错误。

仅重建时需要原数据库、训练图像特征、Pillow、匹配 PyTorch 的 torchvision 及 [OpenAI CLIP](https://github.com/openai/CLIP/tree/a1d071733d7111c9c014f024669f959182114e33)。在独立环境安装 `python -m pip install git+https://github.com/openai/CLIP.git@a1d071733d7111c9c014f024669f959182114e33`，下载[官方 ViT-L/14 权重](https://openaipublic.azureedge.net/clip/models/b8cca3fd41ae0c99ba7e8951adf17d267cdb84cd88be6f7c2e0eca1737a03836/ViT-L-14.pt) 后执行以下命令。重建建议用 CPU，对照原 assets 后再决定是否更换。不要在已有实验中更换特征。

```bash
python v3/prepare_text.py /path/to/paired_data.sqlite --weights /path/to/ViT-L-14.pt --out rebuilt_assets
```

代码会核验权重摘要，使用训练 JPEG 抽查特征，并按词表计算文本向量。默认标准提示词为 `a photo of a {concept}`。带数字后缀的词依据训练图片人工区分。训练时每折仅截取拟合类的文本向量，推理不读取文本。
