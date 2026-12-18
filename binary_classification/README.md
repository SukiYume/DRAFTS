<h1 align="center">DRAFTS · 候选二分类</h1>

<p align="center"><strong>从消色散时频切片判断候选是否包含脉冲，并导出每个样本的正类概率。</strong><br>本目录可独立运行。</p>

<p align="center">
  <img alt="Python 3.10+" src="https://img.shields.io/badge/Python-3.10%2B-3776ab?style=flat-square">
  <img alt="Model ConvNeXt" src="https://img.shields.io/badge/Model-ConvNeXt-238636?style=flat-square">
  <img alt="Training PyTorch" src="https://img.shields.io/badge/Training-PyTorch-ca4828?style=flat-square">
</p>

<p align="center"><a href="#分类流程">分类流程</a> · <a href="#安装与数据">安装与数据</a> · <a href="#快速训练">快速训练</a> · <a href="#推理与输出">推理与输出</a></p>

---

## 分类流程

`binary_train.py` 按标签分层切分样本，在验证集上选择权重。`binary_infer.py` 输出逐样本预测，`visual_data.ipynb` 可查看时频图和 Grad-CAM 热力图。

## 安装与数据

在本目录使用 Python 3.10+ 和匹配 CUDA 的 PyTorch、torchvision。训练脚本使用 Bash。

```bash
python -m pip install -r requirements.txt
```

[Hugging Face 分类数据](https://huggingface.co/datasets/TorchLight/DRAFTS/tree/main) 中的 `class-data.zip` 按 `True/` 和 `False/` 存放 NPY。将两类切片分别写入 `True_FRB.h5` 和 `False_FRB.h5`，用原文件名填写 `names`，按图像写入顺序从 0 编排 `idx`。

按下表在 `Data/` 中准备两类样本。程序读取其中已有的 H5，按文件名和 `idx` 去重。

| 类别 | 文件名 | 标签 |
| --- | --- | --- |
| 脉冲 | `True_FRB.h5`、`True_LPT.h5` | `1` |
| 背景与干扰 | `False_FRB.h5`、`False_LPT.h5`、`False_FRB20240114A.h5` | `0` |

每个文件提供 `images`、`labels`、`idx` 和 `names`，可选 `sources`。`images` 存储 512 × 512 时频切片，`idx` 指向文件内的图像行。训练集对负样本和部分 LPT 样本过采样，验证集每个样本只计一次。

## 快速训练

`train.sh` 的前两个参数为 GPU 编号和模型别名。以下示例分别使用单卡和双卡。

```bash
bash train.sh "0" small
DATA_PATH=./Data LOG_DIR=./logs/multi bash train.sh "0,1" spp-tiny
```

| 模型别名 | 模型类型 | 训练输入 |
| --- | --- | --- |
| `tiny`、`small`、`base`、`large` | `ConvNeXtNet` | 固定 512 × 512 |
| `spp-tiny`、`spp-small` | `SPPConvNeXt` | 128 至 512 的随机多尺度输入 |

| 选项 | 默认值 | 用途 |
| --- | --- | --- |
| `DATA_PATH`、`LOG_DIR` | 本目录的 `Data/` 和按模型命名的 `logs/` 子目录 | 数据与训练输出 |
| `BATCH_SIZE`、`EPOCHS`、`NUM_WORKERS` | `32`、`50`、`16` | 每卡批量、训练轮数、每个训练进程的数据加载进程数。`BATCH_SIZE=0` 由训练入口选取批量 |
| `--train-ratio`、`--seed` | `0.8`、`42` | 训练比例和随机种子 |
| `--best-metric` | `f1` | 用于选择最佳验证轮次的 EMA 指标 |

脚本将第三个及后续参数传给 `binary_train.py`。默认加载 ImageNet 预训练权重，离线从头训练可追加 `--no-pretrained`。用 `--resume` 指定 `last_checkpoint.pth` 可恢复训练。

## 推理与输出

搜索默认使用 `small` 模型。推理脚本的默认骨干网络为 `convnext_tiny`。使用单卡示例训练的权重或 Hugging Face 上的 [ConvNeXt Small 分类器](https://huggingface.co/TorchLight/DRAFTS/resolve/main/binary_best_model_conv_small_ema.pth) 时，将 `--weights` 指向对应文件，并按下例指定 `convnext_small`。

```bash
python binary_infer.py --data-path ./Data \
  --weights ./logs/logs_binary_convnext_small/best_model_ema.pth \
  --model-type ConvNeXtNet --model-name convnext_small --output ./binary_predictions.csv
```

- 训练目录包含每轮模型和 EMA 权重、`best_model.pth`、`best_model_ema.pth`、`last_checkpoint.pth` 与 `logs.json`。
- `binary_predictions.csv` 记录样本来源、标签 `label`、预测类别 `pred` 和两类概率 `prob_false`、`prob_true`。终端准确率覆盖输入目录的全部去重样本，评估泛化能力时请用 `--data-path` 指定独立测试集。

**部署到搜索目录**

- 将选定的 `ConvNeXtNet` 权重 `best_model_ema.pth` 复制到 `search_pipeline/models/`，以 `classifier.pth` 保存。
- 在 `d-center-binary-gate.py` 或 `d-dm-time.py` 底部设置 `classifier_ckpt = './models/classifier.pth'`，将 `classifier_name` 设为训练时的骨干名称，例如 `'convnext_small'`。

---

<p align="center"><sub>DRAFTS · 从候选时频图到分类概率</sub></p>
