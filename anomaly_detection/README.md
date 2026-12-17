<h1 align="center">DRAFTS · Anomaly Detection</h1>

<p align="center">
  <strong>基于 AE/VAE 重建误差与时间预测一致性的射电时频图异常检测</strong><br>
  支持 ConvNeXt-Tiny 与 ResNet18 编码器、门控跳连解码器、多卡 DDP 训练与潜空间可视化。
</p>

<p align="center">
  <img alt="Python 3.10+" src="https://img.shields.io/badge/Python-3.10%2B-3776ab">
  <img alt="PyTorch 2.3+" src="https://img.shields.io/badge/PyTorch-2.3%2B-ee4c2c">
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

本目录实现面向射电时频动态谱的无监督异常检测流水线，可独立复制部署。模型接收 `(512, 512)` 归一化时频切片，支持单切片重建与用前一切片预测当前切片（`--pred`）两种模式；异常分数由逐像素 SmoothL1 误差的均值与 99% 分位数较大值构成，VAE 模式再叠加 `beta * mean(KL)`。

| 文件 | 职责 |
| --- | --- |
| `prepare_data.py` | 递归读取 PSRFITS，完成偏振合并、512 频段平均、多倍率时间下采样与 1%–99% 分位归一化，原子写入 HDF5 |
| `dataset_h5.py` | 提供单切片数据集 `H5RadioDataset`、严格连续切片对 `H5PairDataset` 与二维数据增强 |
| `models.py` | 定义 ConvNeXt/ResNet18 编码器、门控跳连解码器、AE/VAE 模型、训练损失、异常分数与权重加载 |
| `train_ddp.py` | 支持单卡与 `torchrun` 多卡 DDP 训练，按源 FITS 路径分组划分训练与验证集 |
| `run_inference.py` | 支持 HDF5 或 FITS 直接推理、统计或固定阈值异常筛选、结果导出与 Top-N 可视化 |
| `extract_latents.py` | 单次前向导出 VAE 池化潜变量均值与异常分数，并生成 UMAP/t-SNE 二维图 |
| `train.sh` | 集中配置的训练启动脚本，按 `CUDA_VISIBLE_DEVICES` 自动选择 `python` 或 `torchrun` |

## Workflow

```mermaid
flowchart LR
    A["PSRFITS Observations"] --> B["prepare_data.py<br/>512x512 HDF5 Slices"]
    B --> C["train_ddp.py / train.sh<br/>AE or beta-VAE"]
    C --> D["best_loss_model.pth"]
    B --> E["run_inference.py<br/>Scores + Threshold"]
    D --> E
    E --> F["results.npz / anomalies.txt / Plots"]
    D --> G["extract_latents.py<br/>UMAP / t-SNE"]
    B --> G
```

## Installation

需要 Python 3.10+ 与 PyTorch 2.3+，在当前目录安装依赖：

```bash
python -m pip install -r requirements.txt
```

`fitsio` 用于快速读取 PSRFITS；不可用时 `prepare_data.py` 会自动回退到 `astropy.io.fits`。离线训练请传入 `--no_pretrained` 跳过 ImageNet 预训练权重下载。

## Quick start

### 1. 准备 HDF5 切片

输入支持单个 FITS 文件、目录（递归扫描 `.fit`/`.fits`）或通配符：

```bash
python prepare_data.py /path/to/observation_a /path/to/observation_b --output /path/to/train.h5 --down_times 8 16 32 64 128 256 --num_workers 8
```

生成的 HDF5 包含四个对齐数据集：`images`（`(N, 512, 512)`，`float32`，轴顺序 `(time, frequency)`）、`names`（`(N, 1)`，UTF-8 源路径）、`down_time`（`(N, 1)`，`int32`）和 `slice_idx`（`(N, 1)`，`int32`）。

### 2. 训练模型

单卡 AE 训练：

```bash
python train_ddp.py --h5_path /path/to/train.h5 --model ae --encoder convnext --epochs 50 --batch_size 32 --augment
```

多卡 VAE 训练（相邻切片预测模式增加 `--pred`）：

```bash
torchrun --standalone --nproc_per_node=8 train_ddp.py --h5_path /path/to/train.h5 --model vae --encoder convnext --latent_dim 128 --kl_weight 0.1 --kl_warmup_epochs 10 --epochs 50 --batch_size 32 --augment
```

`train.sh` 默认使用 ConvNeXt VAE 和 4 张卡。单卡运行 `CUDA_VISIBLE_DEVICES=0 H5_PATH=/path/to/train.h5 bash train.sh`。每次训练在 `output_dir/YYYYMMDD_HHMMSS_ffffff/` 下保存 `Epoch*.pth`、`best_loss_model.pth`、`last_checkpoint.pth` 与 `logs.npy`。

### 3. 异常推理

对已有 HDF5 推理并绘制 Top-20 异常切片（也可改用 `--fits_dir /path/to/fits` 直接从原始观测推理）：

```bash
python run_inference.py --h5_path /path/to/test.h5 --model_path /path/to/best_loss_model.pth --model vae --encoder convnext --latent_dim 128 --kl_weight 0.1 --plot_anomalies
```

推理输出到 `output_dir/YYYYMMDD_HHMMSS_ffffff/`，包含 `results.npz`、`score_distribution.png`、`anomalies.txt` 与可选的 `anomaly_images/`。`3sigma`、`iqr`、`percentile` 阈值均从当前批次估计，跨观测比较请先在正常校准集确定数值并用 `--threshold VALUE` 固定。

### 4. 潜空间可视化

```bash
python extract_latents.py --h5_path /path/to/test.h5 --model_path /path/to/best_loss_model.pth --encoder convnext --latent_dim 128 --kl_weight 0.1 --method umap --output_dir /path/to/latents
```

输出 `latents.npz`、`embedding_<method>.npz` 与 `latent_space_<method>.png`，降维至少需要 3 个样本。

## Configuration

| 参数 | 默认值 | 适用脚本 | 说明 |
| --- | --- | --- | --- |
| `--down_times` | `8 16 32 64 128 256`（预处理）；`None`（训练/推理全量） | `prepare_data.py` / `train_ddp.py` / `run_inference.py` | 时间下采样倍率列表 |
| `--model` | `ae` | `train_ddp.py` / `run_inference.py` | 模型类型：`ae` 或 `vae` |
| `--encoder` | `convnext` | 全部模型入口 | 编码器：`convnext` 或 `resnet18` |
| `--pred` | `False` | `train_ddp.py` / `run_inference.py` | 用同一 FITS 同倍率的连续前一切片预测当前切片 |
| `--latent_dim` | `128` | 全部模型入口 | VAE 空间潜变量通道数 |
| `--kl_weight` | `0.1` | 全部模型入口 | VAE 损失与异常分数中的 KL 权重 `beta` |
| `--kl_warmup_epochs` | `10` | `train_ddp.py` | KL 权重从 0 线性预热到 `--kl_weight` 的轮数 |
| `--val_ratio` | `0.1` | `train_ddp.py` | 按源文件分组划分验证集的比例（`[0, 1)`） |
| `--threshold_method` | `3sigma` | `run_inference.py` | 自适应阈值方法：`3sigma`、`iqr` 或 `percentile` |
| `--threshold` | `None` | `run_inference.py` | 固定异常判定阈值，设置后覆盖 `--threshold_method` |

---

<p align="center"><sub>DRAFTS Anomaly Detection · Unsupervised radio dynamic-spectrum anomaly discovery</sub></p>
