<h1 align="center">DRAFTS</h1>

<p align="center">
  <b>Deep learning-based RAdio Fast Transient Search pipeline</b><br/>
  面向快速射电暴与单脉冲的深度学习搜索流水线
</p>

<p align="center">
  <a href="https://github.com/SukiYume/DRAFTS"><img src="https://img.shields.io/badge/Transient%20Search-DRAFTS-da282a?style=flat-square" alt="DRAFTS"></a>
  <a href="https://arxiv.org/abs/2410.03200"><img src="https://img.shields.io/badge/arXiv-2410.03200-b31b1b?style=flat-square" alt="arXiv"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green?style=flat-square" alt="License"></a>
  <a href="https://github.com/SukiYume/AFTER"><img src="https://img.shields.io/badge/Post--search-AFTER-1f6feb?style=flat-square" alt="AFTER"></a>
</p>

<p align="center">
  <a href="#项目简介">项目简介</a> ·
  <a href="#仓库结构">仓库结构</a> ·
  <a href="#环境安装">环境安装</a> ·
  <a href="#快速开始">快速开始</a> ·
  <a href="#模块独立性与共享文件">模块独立性与共享文件</a> ·
  <a href="#快速验证与引用">快速验证与引用</a>
</p>

---

## 项目简介

**DRAFTS** 是一套面向射电望远镜观测数据的深度学习单脉冲搜索流水线（详见论文 [arXiv:2410.03200](https://arxiv.org/abs/2410.03200)），覆盖模拟训练数据构建、CenterNet 候选检测器训练、ConvNeXt 候选二分类器训练、自编码器异常检测、FAST 真实观测 GPU 搜索以及 raw8 / packed2 注入基准评估。

生产盲搜采用四阶段 GPU 常驻流水线：CPU 线程预读原始整数 PSRFITS -> GPU 一次上传后完成动态 RFI 掩码与原始分辨率细通道消色散 -> CenterNet 在 512 × 512 time-DM 图中定位候选 TOA 与 DM -> ConvNeXt 对候选原始与掩码消色散时频切片双轮复核并输出候选清单与诊断图。

```mermaid
flowchart LR
    BG["真实背景 FITS"] --> DG["dataset_generation<br/>模拟 FRB 注入与 time-DM H5"]
    DG --> OD["object_detection<br/>CenterNet 检测器训练"]
    CLS_DATA["正负候选 H5 数据集"] --> BC["binary_classification<br/>ConvNeXt 二分类器训练"]
    BG --> AD["anomaly_detection<br/>自编码器 / VAE 异常检测"]
    OBS["FAST 观测 FITS"] --> SP["search_pipeline<br/>GPU 盲搜 / Fixed-DM / PBS"]
    OD -->|"detector 权重"| SP
    BC -->|"classifier 权重"| SP
    SP --> OUT["candidate_manifest.jsonl<br/>与 JPG / NPY 诊断图"]
    BG --> IB["injection_benchmark<br/>raw8 / packed2 注入与 PRESTO 对照"]
    OD -->|"detector 权重"| IB
    BC -->|"classifier 权重"| IB
```

## 仓库结构

六个一级目录各自包含实现、依赖清单与使用说明。复制任意一个目录并准备相应的数据和权重即可单独运行。

| 目录 | 职责 | 详细文档 |
|---|---|---|
| [`anomaly_detection/`](anomaly_detection/) | ConvNeXt 自编码器 / VAE 无监督与异常检测（数据准备、DDP 训练、隐空间提取与推理打分） | [README](anomaly_detection/README.md) |
| [`binary_classification/`](binary_classification/) | ConvNeXt / SPPConvNeXt 候选二分类器训练、推理与数据可视化 | [README](binary_classification/README.md) |
| [`dataset_generation/`](dataset_generation/) | 统一真实背景时频信号注入（支持导出评估用 raw8 / packed2 FITS）与多尺度 512 × 512 time-DM H5 训练集构建 | [README](dataset_generation/README.md) |
| [`injection_benchmark/`](injection_benchmark/) | 受控 raw8 / packed2 注入生成、DRAFTS 搜索评估、真值匹配、多批次汇总与 PRESTO 基线对照 | [README](injection_benchmark/README.md) |
| [`object_detection/`](object_detection/) | CenterNet 中心点检测器训练（支持 ResNet-18 / ConvNeXt）、评估与推理 | [README](object_detection/README.md) |
| [`search_pipeline/`](search_pipeline/) | 可独立部署的 FAST 真实观测搜索 runtime（GPU 盲搜、Fixed-DM、`.fits.xz` 批处理与 PBS 提交） | [README](search_pipeline/README.md) |

## 环境安装

前置环境需要 Python 3.10+；GPU 训练、数据生成与真实观测搜索需要 NVIDIA GPU 及兼容的 CUDA、PyTorch 与 CuPy。

1. 创建虚拟环境并安装与目标 CUDA 版本匹配的 PyTorch / torchvision（参考 [PyTorch 官方安装页](https://pytorch.org/get-started/locally/)）。
2. 安装全仓库通用依赖（或仅安装所需子目录下的 `requirements.txt`）以及匹配的 CuPy：

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -r requirements.txt
python -m pip install cupy-cuda12x
```

3. 下载公开预训练权重与数据集（发布于 [Hugging Face 模型仓库](https://huggingface.co/TorchLight/DRAFTS) 与 [数据集仓库](https://huggingface.co/datasets/TorchLight/DRAFTS)）。默认搜索链路需要两份权重，放入 `search_pipeline/models/`（注入基准同放至 `injection_benchmark/search_runtime/models/`）：

| 角色 | 文件名 |
|---|---|
| CenterNet ConvNeXt-Tiny detector v10 | `object_best_model_centernet_conv_tiny_ema_v10.pth` |
| ConvNeXt-Small binary classifier | `binary_best_model_conv_small_ema.pth` |

```bash
mkdir -p search_pipeline/models
curl -fL -o search_pipeline/models/object_best_model_centernet_conv_tiny_ema_v10.pth https://huggingface.co/TorchLight/DRAFTS/resolve/main/object_best_model_centernet_conv_tiny_ema_v10.pth
curl -fL -o search_pipeline/models/binary_best_model_conv_small_ema.pth https://huggingface.co/TorchLight/DRAFTS/resolve/main/binary_best_model_conv_small_ema.pth
```

## 快速开始

### 1. 训练数据生成与模型训练

以下各条命令从仓库根目录运行。生成脚本从连续 M01 背景生成五字段 H5 和逐帧标注字典。检测训练直接读取该输出目录。二分类和异常检测各自使用对应的 H5。

```bash
BACKGROUND_ROOTS=/path/to/background_fits DATASET_NAME=sim bash dataset_generation/generate.sh "0,1" /path/to/centernet_data
DATA_PATH=/path/to/centernet_data bash object_detection/train.sh "0,1" centernet-conv-tiny
DATA_PATH=/path/to/binary_h5 bash binary_classification/train.sh "0" small
CUDA_VISIBLE_DEVICES=0 H5_PATH=/path/to/train.h5 bash anomaly_detection/train.sh
```

### 2. FAST 真实观测搜索

单段盲搜先用 `--dry-run` 确认任务分片与输出路径，生产规模先构建任务清单再通过 `s-pbsspt.py` 提交（详见 [`search_pipeline/README.md`](search_pipeline/README.md)）：

```bash
CUDA_VISIBLE_DEVICES=0 python search_pipeline/t-blind-section.py --section 0 --gpu-num 1 --data-path /path/to/fast_observation/source/date --output-root /path/to/outputs/blind --beam M01 --dry-run
python search_pipeline/c-manifest-build.py --data-path /path/to/observations --beam-filter all --output /path/to/task_manifest.json
python search_pipeline/s-pbsspt.py -s d-center-binary-gate.py -n 1:8 -j drafts -d
```

已知 DM 复查使用 `d-dm-time.py`，压缩 `.fits.xz` 观测批处理使用 `search_xzdata/run_fixed_dm_xz.sh`。

### 3. 受控注入基准评估

两种搜索入口读取相同的注入 FITS 与真值清单。PRESTO 的依赖与批量评估参数见[注入基准说明](injection_benchmark/README.md)。

```bash
python injection_benchmark/generate_injections.py --background-dir /path/to/background_fits --output-root /path/to/simdata --run-label demo --count 64
bash injection_benchmark/run_centernet.sh /path/to/simdata/demo_raw8
bash injection_benchmark/run_presto.sh /path/to/simdata/demo_raw8
```

## 模块独立性与共享文件

跨目录使用的模型、搜索核和注入器通过逐字复制保持独立。修改时同步下表列出的全部副本。

| 共享文件 | 同步位置 |
|---|---|
| `signal_injection.py` | `dataset_generation/signal_injection.py`、`injection_benchmark/signal_injection.py` |
| `generate_injections.py` | `dataset_generation/generate_injections.py`、`injection_benchmark/generate_injections.py` |
| `binary_model.py` | `binary_classification/binary_model.py`、`search_pipeline/binary_model.py`、`injection_benchmark/search_runtime/binary_model.py` |
| `centernet_model.py` | `object_detection/centernet_model.py`、`search_pipeline/centernet_model.py`、`injection_benchmark/search_runtime/centernet_model.py` |
| `centernet_eval.py` | `object_detection/centernet_eval.py`、`search_pipeline/centernet_eval.py`、`injection_benchmark/search_runtime/centernet_eval.py` |
| `d-center-binary-core.py` | `search_pipeline/` 与 `injection_benchmark/search_runtime/` 全文同步。生成目录只取观测参数、掩码和消色散段。两个搜索入口与生成目录的 RFI 掩码逐字同步 |

DRAFTS 负责在原始观测数据中发现并筛选暂现源候选；当候选 TOA 与 DM 确认后，可将后续裁切、定标与偏振物理测量交给 [AFTER](https://github.com/SukiYume/AFTER)。

## 快速验证与引用

环境配置完成后，可在仓库根目录执行静态语法检查与基础依赖自检：

```bash
python -c "import numpy, scipy, h5py, astropy, torch, torchvision; print('common imports OK')"
python search_pipeline/s-pbsspt.py --help
python -m compileall -q anomaly_detection binary_classification dataset_generation injection_benchmark object_detection search_pipeline
```

如本项目对你的研究有帮助，请引用 [DRAFTS 论文](https://arxiv.org/abs/2410.03200)，并在方法部分说明使用的模型权重、搜索参数与数据格式。本项目基于 [MIT License](LICENSE) 开源。

---

<p align="center">
  <sub>DRAFTS · Searching for fast radio transients with deep learning</sub>
</p>
