<h1 align="center">DRAFTS · Object Detection (CenterNet)</h1>

<p align="center">
  <strong>512×512 time–DM 图像 CenterNet 中心点检测器训练、评估与抽查可视化</strong><br>
  支持 ResNet18 / ConvNeXt-Tiny / ConvNeXt-Small、多卡 DDP 通信预检、BF16 AMP、Foreach EMA 与 SWA。
</p>

<p align="center">
  <img alt="Python 3.10+" src="https://img.shields.io/badge/Python-3.10%2B-3776ab">
  <img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-DDP%20%2B%20BF16-ee4c2c">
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

本目录实现 DRAFTS 搜索链路第一阶段的 CenterNet 中心点检测器，从 512×512 time–DM 图像中预测候选中心（对应 TOA 与 DM），可独立复制运行。默认部署 backbone 为 `convnext_tiny`。检测头只输出 stride-4 的中心 heatmap 与亚像素 offset，验证阶段按召回优先综合分数 `0.50 * recall + 0.20 * precision + 0.30 * center_quality` 挑选最优 EMA 权重。

| 文件 | 职责 |
| --- | --- |
| `centernet_data.py` | 扫描 H5 训练集、按 `(h5_path, original_slice)` 分组切分、多数据源配比与过采样、2×2/1×2/2×1 mosaic 及关键点增强 |
| `centernet_model.py` | CenterNet 多尺度融合结构与 FP32 focal/offset 损失；与 `search_pipeline/centernet_model.py`、`injection_benchmark/search_runtime/centernet_model.py` 逐字同步 |
| `centernet_eval.py` | 3×3 峰值解码、贪心中心距离匹配与召回优先指标汇总；与 `search_pipeline/centernet_eval.py`、`injection_benchmark/search_runtime/centernet_eval.py` 逐字同步 |
| `centernet_train.py` | 单卡或 DDP 训练入口，内置 NCCL 预检、分片验证、Foreach EMA、断点续训与 SWA 平均 |
| `centernet_infer.py` | 复现验证集划分并可视化真值与预测中心 |
| `train.sh` | 封装常用 backbone 别名与自适应有效 batch size 的单卡或多卡训练脚本 |

## Workflow

```mermaid
flowchart LR
    A["CenterNet H5 Datasets"] --> B["centernet_data.py<br/>Grouped Split + Oversample"]
    B --> C["centernet_train.py / train.sh<br/>DDP + BF16 + EMA + SWA"]
    C --> D["best_model_ema.pth / swa_model_ema.pth"]
    A --> E["centernet_infer.py<br/>Visual Inspection"]
    D --> E
```

## Installation

在当前目录安装 Python 依赖（PyTorch 需先匹配节点 CUDA 版本安装）：

```bash
python -m pip install -r requirements.txt
```

## Quick start

### 1. H5 数据契约

加载器扫描 `--data-path` 下全部 `.h5` 文件，每个文件需包含 `images`（`(N, 512, 512)`）、`annotations`（`(M, 5)`，列为 `[image_index, left, top, width, height]`）和 `original_slice`（`(N,)`，物理 scene 分组键）。图像支持 float16 和 float32，读入后统一为 float32。负样本占位行 `[i, -1, -1, -1, -1]` 会被过滤。其他字段不参与训练。按文件路径和场景编号分组后，整组进入训练集或验证集。

### 2. 训练模型

单卡直接训练，多卡先做 NCCL 通信预检，失败时关闭 P2P 和 IB 重试。模型可选 `centernet-resnet18`、`centernet-conv-tiny` 与 `centernet-conv-small`。

```bash
bash train.sh "0" centernet-conv-tiny
DATA_PATH=/path/to/centernet_h5 BATCH_SIZE=24 EPOCHS=50 ./train.sh "0,1,2,3,4,5,6,7" centernet-conv-tiny
```

以下命令直接调用 Python 入口。

```bash
python centernet_train.py --data-path /path/to/centernet_h5 --backbone convnext_tiny --batch-size 24 --epochs 50 --amp --log-dir /path/to/runs/centernet-conv-tiny
```

训练产物保存在 `--log-dir` 下，包含 `best_model_ema.pth`、`best_model.pth`、`swa_model_ema.pth`、`last_checkpoint.pth`、`logs_centernet.json` 与 `args.json`。部署到 `search_pipeline/models/` 时通常复制选定的 EMA 权重为 `object_best_model_centernet_conv_tiny_ema_v10.pth`。

### 3. 验证集抽查

```bash
python centernet_infer.py --weights /path/to/object_best_model_centernet_conv_tiny_ema_v10.pth --data-path /path/to/centernet_h5 --backbone convnext_tiny --conf 0.3 --start 0 --end 30
```

## Configuration

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--backbone` | `resnet18` | 特征骨干：`resnet18` / `convnext_tiny` / `convnext_small` |
| `--batch-size` | `32` | 单卡 batch size；`train.sh` 未传 `BATCH_SIZE` 时自动按总 batch 128 计算且不超过 32 |
| `--amp` / `--amp-dtype` | `False` / `bfloat16` | 开启 CUDA 混合精度；ConvNeXt 推荐 `bfloat16`，`float16` 自动启用 `GradScaler` |
| `--channels-last` | `True` | CUDA 训练使用 NHWC 内存布局，保存权重自动转回连续布局 |
| `--epochs` / `--close-mosaic-epochs` | `50` / `10` | 总轮数及末尾关闭 mosaic 的轮数 |
| `--dataset-weights` | `''` | 按文件名子串顺序匹配，忽略大小写，例如 `dataset.h5=2,crafts=3,sim=1`。每个文件必须匹配，首个匹配生效。留空采用框数过采样 |
| `--epoch-samples` | `0` | 单轮训练集总样本数；`0` 表示按各分组整遍覆盖自动推导或使用默认框数过采样 |
| `--lr` / `--weight-decay` | `5e-4` / `2e-3` | AdamW 峰值学习率与权重衰减 |
| `--swa-last-n` | `10` | 训练结束时平均最后 N 个 EMA 快照生成 `swa_model_ema.pth`（`<=0` 关闭） |
| `--dist-thr` | `8.0` | 验证匹配中心欧氏距离阈值及 `center_quality` 归一化分母（像素） |
| `--resume` / `--init-weights` | `''` / `''` | 互斥：`--resume` 恢复完整训练断点，`--init-weights` 仅加载纯权重并配合 `--start-epoch` 重置调度 |
| `--work-dir` | `./work/runtime` | 进程临时目录，供 NFS 环境下隔离 worker socket 清理 |

---

<p align="center"><sub>DRAFTS Object Detection · CenterNet candidate localization on 512×512 time–DM maps</sub></p>
