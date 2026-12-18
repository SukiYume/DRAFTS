<h1 align="center">DRAFTS · 时频异常检测</h1>

<p align="center"><strong>用自编码器对多尺度时频切片评分，定位值得复核的观测片段。</strong><br>本目录可独立运行。</p>

<p align="center">
  <img alt="Python 3.10+" src="https://img.shields.io/badge/Python-3.10%2B-3776ab?style=flat-square">
  <img alt="Model AE + VAE" src="https://img.shields.io/badge/Model-AE%20%2B%20VAE-238636?style=flat-square">
  <img alt="Input HDF5" src="https://img.shields.io/badge/Input-HDF5-555555?style=flat-square">
</p>

<p align="center"><a href="#分析流程">分析流程</a> · <a href="#安装与数据">安装与数据</a> · <a href="#快速训练">快速训练</a> · <a href="#推理与阈值">推理与阈值</a> · <a href="#潜空间与依赖">潜空间与依赖</a></p>

---

## 分析流程

`prepare_data.py` 从 FITS 生成归一化时频图，`train_ddp.py` 训练自编码器（AE）或变分自编码器（VAE）。`run_inference.py` 按重建误差和可选的 KL 项为切片打分，`extract_latents.py` 展示 VAE 的潜空间分布。

默认训练任务为单片重建。启用 `--pred` 时，输入为前一张切片，目标为当前切片。训练与推理需要使用相同的模型类型、编码器和任务模式。

## 安装与数据

在本目录使用 Python 3.10+、PyTorch 2.3 及以上版本。GPU 训练需要与 CUDA 匹配的 PyTorch 和 torchvision。

```bash
python -m pip install -r requirements.txt
python prepare_data.py /path/to/observations --output ./train.h5 \
  --down_times 8 16 32 64 128 256 --num_workers 4
```

`prepare_data.py` 优先使用 `fitsio` 加速读取，未安装时自动回退到 `astropy`。

输入接受单个 FITS、目录或通配符。目录扫描会递归查找 `.fit` 与 `.fits`。频率通道数须为 512 的整数倍，每张切片使用 `512 × 时间倍率` 个原始采样点。每个文件只取完整切片。

| H5 数据集 | 形状与类型 | 内容 |
| --- | --- | --- |
| `images` | `(N, 512, 512)`，`float32` | 时间 × 频率，gzip 压缩级别 4 |
| `names` | `(N, 1)`，UTF-8 | 源文件路径 |
| `down_time` | `(N, 1)`，`int32` | 时间下采样倍率 |
| `slice_idx` | `(N, 1)`，`int32` | 源文件内对应倍率的切片编号 |

## 快速训练

`train.sh` 按可见 GPU 数量选择单进程或 `torchrun`。下例显式选择单卡，训练 ConvNeXt VAE。

```bash
CUDA_VISIBLE_DEVICES=0 H5_PATH=./train.h5 OUTPUT_DIR=./outputs bash train.sh
```

| 脚本设置 | 默认值 | 配置方式 |
| --- | --- | --- |
| `H5_PATH`、`OUTPUT_DIR` | 本目录的 `train.h5`、`outputs/` | 环境变量 |
| `CUDA_VISIBLE_DEVICES` | `0,1,2,3` | 环境变量，值为逗号分隔的 GPU 编号 |
| `MODEL`、`ENCODER` | `vae`、`convnext` | 脚本顶部，模型还可选 `ae`，编码器还可选 `resnet18` |
| `EPOCHS`、`BATCH_SIZE`、`LEARNING_RATE` | `50`、`32`、`1e-4` | 脚本顶部，批量按每个进程计算 |
| `LATENT_DIM`、`KL_WEIGHT`、`KL_WARMUP_EPOCHS` | `128`、`0.05`、`5` | VAE 潜变量维数、KL 权重和预热轮数 |

脚本启用数据增强，关闭预训练与相邻切片预测。直接使用 Python 入口可单独配置训练参数。以下示例训练 AE。

```bash
CUDA_VISIBLE_DEVICES=0 python train_ddp.py --h5_path ./train.h5 \
  --model ae --encoder convnext --no_pretrained --augment --output_dir ./ae_runs
```

每次训练在输出根目录内创建带时间戳的子目录，保存 `Epoch*.pth`、`best_loss_model.pth`、`last_checkpoint.pth` 和 `logs.npy`。

## 推理与阈值

以下示例使用 `train.sh` 训练的 VAE。将 `WEIGHTS` 和 `TEST_H5` 设为实际路径。推理入口默认使用 AE，VAE 需要显式传入 `--model vae`。

```bash
WEIGHTS=/path/to/run/best_loss_model.pth
TEST_H5=/path/to/test.h5
python run_inference.py --h5_path "$TEST_H5" --model_path "$WEIGHTS" \
  --model vae --encoder convnext --latent_dim 128 --kl_weight 0.05 \
  --plot_anomalies --top_n 20
```

也可用 `--fits_dir` 代替 `--h5_path`，由推理程序在结果目录生成 `input_data.h5`。重建分数取逐像素 Smooth L1 误差均值与第 99 百分位数中的较大值。VAE 另加权重乘以平均 KL 散度。

默认 `--threshold_method 3sigma` 使用当前数据的均值加三倍标准差，也可选 `iqr`、`percentile`，或用 `--threshold` 指定固定阈值。`inference_results/` 下的时间戳目录包含 `results.npz`、`score_distribution.png` 和 `anomalies.txt`。开启绘图后，排名靠前的切片保存在 `anomaly_images/`。异常分数用于安排人工复核顺序。

## 潜空间与依赖

用相同的 VAE 权重和测试集提取潜变量。`--method` 支持 `umap` 和 `tsne`。

```bash
python extract_latents.py --h5_path "$TEST_H5" --model_path "$WEIGHTS" \
  --encoder convnext --latent_dim 128 --kl_weight 0.05 --method umap --output_dir ./latents
```

输出为 `latents.npz`、`embedding_umap.npz` 与 `latent_space_umap.png`。本目录的 `dataset_h5.py` 和 `models.py` 分别提供数据加载与模型定义。

---

<p align="center"><sub>DRAFTS · 从观测切片追溯异常分数</sub></p>
