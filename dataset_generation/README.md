<h1 align="center">DRAFTS · Dataset Generation</h1>

<p align="center">
  <strong>真实背景时频注入、流水线评估 FITS 导出与多尺度 time–DM 训练集生成</strong><br>
  统一完成原始分辨率暂现源时频注入、8-bit / 2-bit 量化、搜索核一致的 RFI 预处理与多尺度 512×512 H5 构建。
</p>

<p align="center">
  <img alt="Python 3.10+" src="https://img.shields.io/badge/Python-3.10%2B-3776ab">
  <img alt="CuPy GPU" src="https://img.shields.io/badge/GPU-CuPy%20CUDA-76b900">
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

本目录向 FAST 背景的原始采样注入脉冲。每个子脉冲有独立的到达时间和脉宽，频谱包络可叠加闪烁。注入器按白化模板的 L2 范数定标，对两路偏振分别量化，再合成总强度。`signal_injection.py` 和 `generate_injections.py` 与注入基准中的同名文件逐字同步。

## Workflow

```mermaid
flowchart LR
    A["连续 M01 背景"] --> B["多尺度场景与注入"]
    B --> C["通道掩码与可选零 DM 掩码"]
    C --> D["窗口和消色散与正框标注"]
    D --> E["分片合并为 H5 和 JSON"]
    A --> F["独立的全长 FITS 注入与真值清单"]
```

`d-center-binary-core.py` 从搜索核逐字复制观测参数读取、双尺度有界方差掩码、子带同步检验与窗口和消色散。注入、背景与单爆发图采用同一组掩码，净响应取单爆发图减去背景图。每张图取 1024 个 DM trial，两行平均为一个 DM 像素，再按 1% 和 99.5% 分位归一化。

## Installation

安装基础依赖，并按运行节点的 CUDA 版本安装匹配的 CuPy（例如 `cupy-cuda12x`）：

```bash
python -m pip install -r requirements.txt
python -m pip install cupy-cuda12x
```

## Quick start

准备连续编号的 `*-M01_????.fits`，频率升序、8 位 AA/BB，通道数为 512 的整数倍。每次观测首尾各跳过 10 个文件，默认至少还需 8 个文件。GPU 显存需容纳完整场景的总强度、窗口和与时移表。多卡时每张卡独立读取背景段。

```bash
export BACKGROUND_ROOTS="/path/to/background_fits"
bash generate.sh
DATASET_NAME=trial COUNT=8 DELETE_SHARDS=0 bash generate.sh "0" output_trial
python preview_multiscale.py --input output_trial/centernet_dataset_trial.h5 --count 8
DATASET_NAME=multi bash generate.sh "0,1" /path/to/output
```

`generate.sh` 先运行 `multiscale_dataset.py --prepare`，再按卡号列表将分片轮流分给各个进程。全部成功后由 `finalize_multiscale.py` 直接复制压缩块。若进程失败，保留分片和清单。已有分片的目录可按下列命令继续，单进程会跳过完整分片。

```bash
CUDA_VISIBLE_DEVICES=0 python multiscale_dataset.py --output output_trial --slot 0 --slots 1
python finalize_multiscale.py --output output_trial --dataset-name recovered --delete-shards
```

全长 FITS 导出使用单独入口，输出 `simdata/demo_raw8`、`simdata/demo_packed2` 和各自的 `truth_manifest.jsonl`。

```bash
python generate_injections.py --background-dir /path/to/rawdata --output-root simdata --run-label demo --count 64
```

## Configuration

脚本参数依次为 GPU 编号和输出目录，默认取 `GPUS=0` 与 `OUTPUT_DIR=本目录/output`。`BACKGROUND_ROOTS` 接受空格分隔的多个根目录。`DATASET_NAME=sim`、`COUNT=240000`、`SHARD_SIZE=1000`、`SEED=20261216`、`DELETE_SHARDS=1` 均可通过环境变量覆盖。第三个及后续位置参数交给准备阶段，物理与采样参数集中在 `multiscale_dataset.py` 顶部。

| 参数 | 选项 | 默认值 | 说明 |
| --- | --- | --- | --- |
| 背景段长与复用 | `--segment-files` / `--scenes-per-segment` | `16` / `125` | 单次读入内存的连续 FITS 数（约 103 s）及每段生成的独立注入场景数 |
| 目标 S/N 分布 | `--snr-range` / `--snr-index` | `3.5–100` / `1.4` | 初始密度 $\propto \text{S/N}^{-\alpha}$，强脉冲增强场景的主峰目标 S/N 取 60 至 260，峰后恢复振幅为 −20% |
| DM 范围与低 DM 加密 | `--dm-range` / `--low-dm-fraction` | `5–4000` / `0.30` | 色散量范围（pc cm$^{-3}$）及在 `[dm_min, 200]` 对数加密抽样的比例 |
| 负 DM 窗与贴边比例 | `--negative-dm-fraction` / `--edge-fraction` | `0.20` / `0.25` | 低 DM 信号允许负 `dm_start` 对称窗口的比例及四边贴边落点比例 |
| 中心频率与带宽 | `--center-mhz` / `--bandwidth-mhz` | `1000–1500` / `50–500` | 中心频率均匀分布、频谱 FWHM 对数均匀分布（MHz） |
| 脉宽与散射 | `--width-ms` / `--scatter-ms` | `0.2–500` / `0.01–100` | 本征子脉冲 FWHM 与 1 GHz 散射时标（15% 精确为 0），覆盖窄 FRB 至秒级 LPT |
| 复杂结构与伴随脉冲 | `--subpulse-prob` / `--scint-prob` / `--companion-prob` | `0.45` / `0.30` / `0.30` | 多子脉冲簇（2 至 14 个分量）、频谱闪烁条纹及同窗多爆发共存比例。分组和同一热图 DM 行的最终正框中心采用 8 像素最小时间间距 |
| 零 DM 硬负样本与过滤 | `--rfi-neg-prob` / `--zero-dm-fraction` | `0.05` / `0.40` | DM 固定为 0 的无框子带干扰场景比例及天文场景开启零 DM 时间掩码的概率 |
| 量化模式 | `--packed2-fraction` | `0.25` | 2-bit 四分位量化场景比例 |
| 时间倍率与窗口跨度 | `--time-factors` / `--block-sizes` / `--dm-spans` | `2..256` / `512..16384` / `64..4096` | 约 25% 的天文视角显式抽取 512 或 1024 点窗口与 128、256 或 512 的 DM 跨度，`dm_step = dm_span / 1024` |
| 视角数与标注门槛 | `--views-per-signal` / `--positive-snr` | `8` / `4.0` | 每场景视角数与正框匹配 S/N 下限 |

高放大视角优先匹配窄脉冲。单峰与多分量包络的目标时长上限分别为视窗的 35% 与 65%。对目标 S/N 至少为 20 的宽脉冲或多分量场景，10% 会增强到 60 至 260，并在两个子脉冲宽度后叠加振幅为 −20% 的恢复分量。正框中心取真实 DM 行的局部净响应峰。同热图行的中心间隔至少 8 像素，保留信噪比较高的框。非负起点、跨度至少 512 的视角会跳过底边 8 像素内的截断半锥。

### 输出格式

`centernet_dataset_<name>.h5` 包含以下五项。训练端按文件与场景编号分组切分。

| 字段 | 类型与形状 | 内容 |
| --- | --- | --- |
| `images` | float16 (N, 512, 512) | gzip 级别 1，每图一个块 |
| `annotations` | float32 (M, 5) | 图像编号、左边界、上边界、宽、高。负样本后四项均为 −1 |
| `original_slice` | int32 (N,) | 同一注入场景共用首帧编号 |
| `original_filename` | UTF-8 (N,) | 主爆发到达时所在的背景文件名 |
| `original_path` | UTF-8 (N,) | 背景文件路径 |

`centernet_dataset_<name>_annotations.json` 用从零开始的帧号字符串索引框列表。负样本值为 `[[-1.0,-1.0,-1.0,-1.0]]`。

---

<p align="center"><sub>DRAFTS Dataset Generation · Unified raw time-frequency injection and multiscale time–DM datasets</sub></p>
