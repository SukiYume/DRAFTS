<h1 align="center">DRAFTS · Binary Classification</h1>

<p align="center">
  <strong>候选 burst 二分类器训练、评估与可视化</strong><br>
  基于单通道 ConvNeXt / SPPConvNeXt 对消色散时频 cutout 复核真假信号，支持多卡 DDP、AMP 与 EMA。
</p>

<p align="center">
  <img alt="Python 3.10+" src="https://img.shields.io/badge/Python-3.10%2B-3776ab">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-DDP%20%2B%20EMA-ee4c2c">
  <a href="https://huggingface.co/TorchLight/DRAFTS"><img alt="Models" src="https://img.shields.io/badge/HuggingFace-Models-ffb000"></a>
  <a href="../LICENSE"><img alt="MIT" src="https://img.shields.io/badge/License-MIT-blue"></a>
</p>

<p align="center">
  <a href="#overview">Overview</a> ·
  <a href="#workflow">Workflow</a> ·
  <a href="#installation">Installation</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#configuration">Configuration</a>
</p>

---

## Overview

本目录实现 DRAFTS 搜索链路第二阶段的候选复核分类器，包含完整的数据读取、模型定义、多卡训练、全量推理与 Grad-CAM 诊断，可单独复制运行。默认部署模型为 `ConvNeXtNet`（`convnext_small`），也可通过 `SPPConvNeXt` 训练支持 128–512 可变尺寸输入的多尺度模型。

| 文件 | 职责 |
| --- | --- |
| `binary_data.py` | 扫描正负样本 H5、按标签分层切分与训练集过采样、去基线归一化及训练增强（max-mixup、拼图、合成干扰、翻转旋转） |
| `binary_model.py` | 定义单通道 `ConvNeXtNet` 与 `SPPConvNeXt`；与 `search_pipeline/binary_model.py`、`injection_benchmark/search_runtime/binary_model.py` 保持逐字同步 |
| `binary_train.py` | 单卡或 `torchrun` 多卡 DDP 训练入口，支持 AMP、EMA、按步余弦调度、断点续训（`--resume`）与微调（`--finetune`） |
| `binary_infer.py` | 按验证预处理对全量 catalog 推理，打印准确率并导出逐样本预测 CSV |
| `train.sh` | 封装常用模型别名的单卡或多卡训练入口 |
| `visual_data.ipynb` | 核对验证预处理流程、正负样本概率预测与正类 Grad-CAM 热力图 |

## Workflow

```mermaid
flowchart LR
    A["True_*.h5 / False_*.h5"] --> B["binary_data.py<br/>Stratified Split + Oversample"]
    B --> C["binary_train.py / train.sh<br/>ConvNeXt + EMA"]
    C --> D["best_model_ema.pth"]
    A --> E["binary_infer.py<br/>Validation Inference"]
    D --> E
    E --> F["binary_predictions.csv"]
    D --> G["visual_data.ipynb<br/>Preprocess + Grad-CAM"]
```

## Installation

在当前目录安装 Python 依赖（PyTorch 需先按目标 CUDA 版本安装）：

```bash
python -m pip install -r requirements.txt
```

## Quick start

### 1. 数据准备

默认从 `./Data/`（或 `--data-path` / `DATA_PATH` 指定目录）读取以下 H5 文件（缺失的文件会自动跳过，但目录内至少需存在一个）：`True_FRB.h5`、`True_LPT.h5`、`False_FRB.h5`、`False_LPT.h5`、`False_FRB20240114A.h5`。每个文件包含 `images`（`(N, 512, 512)` 消色散时频 cutout）、`labels`（`1` 正样本 / `0` 负样本）、`idx`、`names` 以及可选的 `sources`。切分先于过采样，训练集按新 `True_LPT` ×6、负样本 ×2、其余 ×1 重复，验证集不重复。

### 2. 训练模型

使用 `train.sh` 启动单卡或多卡训练（支持的模型别名：`tiny`、`small`、`base`、`large`、`spp-tiny`、`spp-small`）：

```bash
bash train.sh "0" small
DATA_PATH=/path/to/binary_h5 BATCH_SIZE=32 EPOCHS=50 ./train.sh "0,1,2,3" small
```

也可直接调用 `binary_train.py` 精细控制参数：

```bash
python binary_train.py --data-path /path/to/binary_h5 --model-type ConvNeXtNet --model-name convnext_small --batch-size 32 --epochs 50 --log-dir /path/to/runs/binary-small
```

训练产物保存在 `--log-dir` 下，包括每轮原模型与 EMA 权重、`best_model.pth`、`best_model_ema.pth`、`last_checkpoint.pth` 与 `logs.json`。部署到 `search_pipeline/models/` 时通常使用 `best_model_ema.pth` 并命名为 `binary_best_model_conv_small_ema.pth`。

### 3. 全量推理

从 Hugging Face 下载预训练权重或使用自训 EMA 权重运行推理：

```bash
python binary_infer.py --weights /path/to/binary_best_model_conv_small_ema.pth --data-path /path/to/binary_h5 --model-type ConvNeXtNet --model-name convnext_small --output /path/to/binary_predictions.csv
```

## Configuration

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--data-path` | `./Data` | 存放 `True_*.h5` 与 `False_*.h5` 的目录 |
| `--model-type` | `ConvNeXtNet` | 分类器结构：`ConvNeXtNet` 或 `SPPConvNeXt` |
| `--model-name` | `convnext_tiny` | Backbone：`convnext_tiny` / `convnext_small` / `convnext_base` / `convnext_large` |
| `--fix-size` | `True` | `True` 固定 512×512 训练，`False` 按 128–512 随机多尺度缩放 |
| `--batch-size` | `0` | `<=0` 时自动选值（DDP 每卡 16；单卡固定尺寸 64、多尺度 32） |
| `--epochs` | `50` | 总训练轮数 |
| `--lr` | `1e-4` | AdamW 峰值学习率 |
| `--best-metric` | `f1` | 按 EMA 验证集挑选最优权重的指标：`f1` / `recall` / `acc` / `val_loss` |
| `--resume` | `''` | 恢复完整训练断点（`last_checkpoint.pth`） |
| `--finetune` | `''` | 仅加载权重做初始化，优化器与学习率调度从头开始 |

---

<p align="center"><sub>DRAFTS Binary Classification · ConvNeXt burst candidate verification</sub></p>
