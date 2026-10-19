<h1 align="center">DRAFTS</h1>

<div align="center">

**Deep learning-based RAdio Fast Transient Search pipeline**

面向快速射电暴与单脉冲的深度学习搜索流水线

[![DRAFTS](https://img.shields.io/badge/Transient%20Search-DRAFTS-da282a)](https://github.com/SukiYume/DRAFTS)
[![GitHub Stars](https://img.shields.io/github/stars/SukiYume/DRAFTS.svg?label=Stars&logo=github)](https://github.com/SukiYume/DRAFTS)
[![arXiv](https://img.shields.io/badge/arXiv-2410.03200-b31b1b.svg)](https://arxiv.org/abs/2410.03200)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Related](https://img.shields.io/badge/Post--search-AFTER-1f6feb)](https://github.com/SukiYume/AFTER)

[项目概览](#项目概览) ·
[流水线](#drafts-流水线) ·
[快速开始](#快速开始) ·
[训练](#模型训练) ·
[真实数据搜索](#真实数据搜索) ·
[注入基准](#注入基准) ·
[English](README.en.md)

</div>

---

## 项目概览

**DRAFTS** 是一套 Deep learning-based RAdio Fast Transient Search
pipeline，用于在射电望远镜观测数据中搜索快速射电暴（FRB）和其他单脉冲暂现源。
它把传统搜索链路中的消色散、候选定位和候选筛选组织成一套可训练、可部署、可评估的
深度学习工作流。

DRAFTS 的生产搜索由四个阶段组成：

1. **FITS 组织与预取**：按 source/date/beam 建立任务，CPU 线程提前读取当前窗口和后续
   FITS；常规多偏振数据在解码时合并前两路偏振；
2. **GPU 消色散与预处理**：每个原始分辨率窗口以紧凑的 `uint16` 数组上传一次，随后在
   GPU 上完成动态 RFI、细通道消色散以及时间和频率下采样；
3. **目标检测**：CenterNet 从 512 × 512 time–DM 图中定位候选并估计到达时间（TOA）与
   色散量（DM）；
4. **二分类复核**：ConvNeXt 对候选的消色散时频 cutout 分批复核，筛出最终候选。

仓库包含当前使用的训练数据生成、CenterNet 训练、ConvNeXt 分类器训练、真实 FAST
观测搜索，以及 raw8/packed2 注入评估工作流。

> 论文与算法背景：
> [DRAFTS: A Deep Learning-Based Radio Fast Transient Search Pipeline](https://arxiv.org/abs/2410.03200)

### 项目特点

- **端到端搜索**：覆盖训练数据构建、模型训练、真实观测搜索和注入验证；
- **GPU 常驻计算**：RFI、细通道消色散、降采样、目标检测和分类在同一 CUDA 流程中完成，
  CuPy 与 PyTorch 通过 DLPack 共享显存；
- **两阶段候选筛选**：CenterNet 负责定位，ConvNeXt 负责真实性判断；
- **面向真实观测**：当前部署入口围绕 FAST 数据组织，同时保留扩展其他望远镜数据读取
  的接口；
- **独立注入评估**：支持 raw8 与 packed2 数据生成、真值匹配、召回率/误报率统计和
  PRESTO 基线对照；
- **公开资源可用**：[训练数据](https://huggingface.co/datasets/TorchLight/DRAFTS)和
  [预训练模型](https://huggingface.co/TorchLight/DRAFTS)可直接从 Hugging Face 下载，
  并按各工作流 README 的说明部署。

## DRAFTS 流水线

```mermaid
flowchart LR
    A["真实背景 FITS"] --> B["模拟 FRB 注入<br/>dataset_generation"]
    B --> C["time–DM H5 训练集"]
    C --> D["CenterNet 检测器训练<br/>object_detection"]
    BC["正负候选 H5 数据集"] --> E["ConvNeXt 分类器训练<br/>binary_classification"]
    F["真实 FAST FITS"] --> P["CPU 分组、解码与线程预取"]
    P --> U["原始分辨率 uint16<br/>每个窗口上传一次"]
    U --> G["GPU 动态 RFI、细通道消色散<br/>时间与频率下采样"]
    G --> D2["CenterNet 候选定位"]
    D2 --> E2["ConvNeXt 候选复核"]
    E2 --> H["candidate manifest<br/>TOA / DM 与诊断图"]
    I["raw8 / packed2 注入"] --> J["DRAFTS 搜索 runtime"]
    J --> K["truth matching<br/>召回率 / 误报率 / 定位误差"]
```

从使用角度可以把仓库分为三条主线：

| 主线 | 输入 | 输出 |
|---|---|---|
| 模型训练 | 真实背景、模拟注入、训练标注 | CenterNet 与 ConvNeXt checkpoint |
| 真实搜索 | FAST FITS、部署权重、搜索参数 | 候选清单、TOA/DM、诊断图 |
| 注入评估 | 背景 FITS、注入分布、搜索权重 | truth 匹配结果、召回/误报统计、PRESTO 对照 |

## 仓库结构

| 路径 | 在 DRAFTS 中的职责 |
|---|---|
| [`dataset_generation/`](dataset_generation/) | 向真实 FAST 背景注入模拟 FRB，生成 512 × 512 time–DM 图和 CenterNet H5 训练集。 |
| [`object_detection/`](object_detection/) | 训练、评估和推理当前 CenterNet 检测器。 |
| [`binary_classification/`](binary_classification/) | 训练和评估 ConvNeXt/SPPConvNeXt 候选二分类器。 |
| [`anomaly_detection/`](anomaly_detection/) | 使用 ConvNeXt 自编码器/VAE 重建误差发现时频谱异常。 |
| [`search_pipeline/`](search_pipeline/) | 可部署的真实观测搜索入口、fixed-DM follow-up、PBS 提交和后端 benchmark。 |
| [`injection_benchmark/`](injection_benchmark/) | DRAFTS 注入基准：raw8/packed2 生成、搜索、truth matching、汇总和 PRESTO 基线。 |
| [`requirements.txt`](requirements.txt) | 通用 Python 依赖；CUDA 相关包需按运行机器单独匹配。 |

每个工作流目录都有自己的 README，记录更细的参数、输入输出契约和运行注意事项。

## 快速开始

### 前置条件

- [Git](https://git-scm.com/downloads)；
- 带 `venv` 和 `pip` 的 64 位 [Python 3.10+](https://www.python.org/downloads/)；
- 运行训练数据生成、模型训练或真实搜索时，需要 NVIDIA GPU 以及互相兼容的驱动、
  CUDA、PyTorch 和 CuPy；
- 足够存放原始 FITS、训练 H5 和搜索结果的本地或共享存储。

生产入口和训练 wrapper 使用 Bash，PBS 提交仅适用于配置了 PBS 的 Linux 集群。
Windows 可以创建 Python 环境并运行 Python 入口；使用 shell wrapper 时需要 Bash
环境。

### 1. 克隆仓库

```bash
git clone https://github.com/SukiYume/DRAFTS.git DRAFTS
cd DRAFTS
```

### 2. 创建环境

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
```

Windows PowerShell：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -U pip
```

先使用 [PyTorch 官方安装页面](https://pytorch.org/get-started/locally/)生成与目标
CUDA 平台匹配的 `torch`、`torchvision` 安装命令，再安装仓库依赖和对应的 CuPy
构建。下面以 CUDA 12.x 为例：

```bash
python -m pip install -r requirements.txt
python -m pip install -r search_pipeline/requirements.txt
python -m pip install cupy-cuda12x
```

生产搜索环境的补充依赖见
[`search_pipeline/requirements.txt`](search_pipeline/requirements.txt)。正式运行前
检查 CUDA，并把实际 Python、依赖、GPU 与驱动版本随结果归档：

```bash
python -c "import torch, cupy; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'available', torch.cuda.is_available()); print('cupy devices', cupy.cuda.runtime.getDeviceCount())"
```

### 3. 准备数据与模型

[训练数据](https://huggingface.co/datasets/TorchLight/DRAFTS)和
[预训练模型](https://huggingface.co/TorchLight/DRAFTS)公开发布在 Hugging Face。

当前搜索链路使用：

| 任务 | 文件 | SHA-256 |
|---|---|---|
| CenterNet ConvNeXt-Tiny detector v10 | `object_best_model_centernet_conv_tiny_ema_v10.pth` | `bcad4e710f5f1ccd3c8609d35a8d3fbfc36abd1d85bfefd035e945a573fb0629` |
| ConvNeXt-Small binary classifier | `binary_best_model_conv_small_ema.pth` | `2055745aab76ddc16074516aa7b9aafdfaedf16df37ce8924389573eab27ffd8` |

部署真实搜索时可直接下载到 `search_pipeline/models/`：

```bash
mkdir -p search_pipeline/models
curl -fL \
  -o search_pipeline/models/object_best_model_centernet_conv_tiny_ema_v10.pth \
  https://huggingface.co/TorchLight/DRAFTS/resolve/main/object_best_model_centernet_conv_tiny_ema_v10.pth
curl -fL \
  -o search_pipeline/models/binary_best_model_conv_small_ema.pth \
  https://huggingface.co/TorchLight/DRAFTS/resolve/main/binary_best_model_conv_small_ema.pth
```

注入基准使用相同的两个文件，放置位置见
[`injection_benchmark/README.md`](injection_benchmark/README.md)。

## 模型训练

### 训练数据生成

批量入口：

```bash
cd dataset_generation
RAW_DIR=/path/to/background_fits \
GEN_ROOT=/path/to/generated_training_data \
./run_generation.sh
```

默认批次生成 50,000 个唯一注入事件，每个事件构造 4 个 crop，并通过分片控制并发
FITS I/O。主要产物包括训练 H5、标注 JSON、配置、metadata JSONL 和 contact sheet。

完整的注入模型、采样分布、分片合并和检查命令见
[`dataset_generation/README.md`](dataset_generation/README.md)。

### CenterNet 检测器

```bash
cd object_detection
DATA_PATH=/path/to/centernet_data \
BATCH_SIZE=24 \
EPOCHS=50 \
./train.sh "0,1,2,3,4,5,6,7" centernet-conv-tiny
```

当前训练线支持 CenterNet 与 ConvNeXt backbone。部署时把选定的 EMA checkpoint 复制到
`search_pipeline/models/`，并使用搜索入口所要求的文件名。训练参数、数据格式和评估方式见
[`object_detection/README.md`](object_detection/README.md)。

### ConvNeXt 二分类器

```bash
cd binary_classification
DATA_PATH=/path/to/binary_h5 \
EPOCHS=50 \
./train.sh "0,1,2,3" small
```

当前真实搜索通常使用 `convnext_small` 作为候选真实性过滤器，`convnext_tiny` 可作为
更轻量的部署选择。数据组织、模型选择和训练参数见
[`binary_classification/README.md`](binary_classification/README.md)。

## 真实数据搜索

真实搜索代码位于 [`search_pipeline/`](search_pipeline/)，可按该目录边界独立部署到计算节点。

| 任务 | 入口 |
|---|---|
| 未知 DM 盲搜 | `d-center-binary-gate.py` 或 `t-blind-section.py` |
| 已知 DM / 候选 DM follow-up | `d-dm-time.py` |
| PBS 批量提交 | `s-pbsspt.py` |
| binary 模型对比 | `t-binary-bench.sh` |

### 未知 DM 生产流程

大规模目录先生成任务 manifest。每个 PBS section 随后直接加载同一份任务清单，省去重复
遍历共享文件系统。`d-center-binary-gate.py` 使用物理 DM 参数
`dm_min`、`dm_range` 和 `dm_step`，并自动为 section 边界补足色散所需的前后 FITS。

```bash
cd search_pipeline

python c-manifest-build.py \
  --data-path /path/to/fast_observations \
  --beam-filter all \
  --output /path/to/runtime/task_manifest.json

python s-pbsspt.py \
  --script d-center-binary-gate.py \
  --nodes 1:8 \
  --job-name drafts \
  --dry-run
```

生产运行前编辑 `d-center-binary-gate.py` 底部的模型、DM、manifest、输出和 beam 配置，
检查 dry-run 生成的 PBS 文件，然后移除 `--dry-run` 提交。提交器从入口脚本读取
`section_num`，把逻辑 section 均匀分给 GPU 作业；`--workers-per-gpu` 单独控制每块 GPU
同时运行的搜索进程数。

单 section 调试可直接使用命令行入口：

```bash
python t-blind-section.py \
  --section 0 \
  --data-path /path/to/fast_observation \
  --output-root /path/to/drafts_search_output \
  --gpu-num 1 \
  --beam M01 \
  --dm-min 0 \
  --dm-range 4096 \
  --dm-step 1
```

每个搜索进程用 `fits_prefetch_workers` 个 CPU 线程读取并缓存 FITS。GPU 处理当前窗口时，
读取队列继续准备后续文件。候选输出写入
`<save_base>/<source>/CentData/<date>/<beam>/`，并以 `candidate_manifest.jsonl` 记录可供
后续裁切使用的绝对 MJD、TOA、DM、模型分数和诊断文件路径。

### Fixed-DM follow-up

`d-dm-time.py` 在一个已知 DM 上消色散，并按配置的整数时间下采样倍率运行 binary
分类器。通用入口默认使用 `prob=0.6`、`section_num=32` 和倍率 `[8]`；用户可以在
`down_sampling_rate_list` 中配置多个合法倍率。细通道按原始采样消色散后再下采样，GPU
完成预处理和分类。相邻窗口复用 GPU 整数缓存，CPU 后台有界预读 FITS。

输出写入 `<save_base>/<source>/CalData/<date>/<beam>/<rate>/`。当 `save_base` 的末级目录
已经等于 source 名时，入口会直接复用该目录，路径中只保留一层 source。

盲搜需要检测器和分类器两份权重，fixed-DM 搜索只需要分类器权重；文件放入
`search_pipeline/models/`。完整参数、FITS 预取、
manifest、输出规则、fixed-DM 用法和排错表见
[`search_pipeline/README.md`](search_pipeline/README.md)。

## 注入基准

[`injection_benchmark/`](injection_benchmark/) 用于检验 DRAFTS 在受控注入信号上的
搜索表现，覆盖信号生成、raw8/packed2 搜索、真值匹配、批次汇总和 PRESTO 基线对照。

主要入口：

| 文件 | 作用 |
|---|---|
| `generate_injections.py` | 向真实背景注入模拟 FRB，生成 raw8，并可同步生成 packed2。 |
| `run_campaign.py` | 调度生成、搜索、分析和聚合，支持 generate-only 与 search-only。 |
| `launch_search.py` | 启动注入基准专用 DRAFTS 搜索 runtime。 |
| `evaluate_results.py` | 匹配 truth 与候选，计算召回、误报和参数分箱结果。 |
| `aggregate_results.py` | 汇总多个 batch 的分析结果。 |
| `search_runtime/` | 注入基准使用的精简搜索代码与权重占位说明。 |
| `presto_runtime/` | PRESTO blind-search 基线与阈值扫描代码。 |

首次运行先用小批次 dry-run 检查路径和调度计划：

```bash
python injection_benchmark/run_campaign.py \
  --background-dir /path/to/background_fits \
  --work-root /path/to/injection_runs \
  --sim-root /path/to/injection_runs/simdata \
  --truth-root /path/to/injection_runs/truth_archive \
  --run-label example_campaign \
  --batches 1 \
  --count-per-batch 32 \
  --gpu-num 1 \
  --gpu-ids 0 \
  --dry-run
```

完整生成、search-only、权重放置、raw8/packed2 并行搜索、truth matching 容差和
PRESTO 对照见
[`injection_benchmark/README.md`](injection_benchmark/README.md)。

## 快速验证

下载模型并完成环境安装后，从仓库根目录运行：

```bash
python -c "import numpy, scipy, h5py, astropy, torch, torchvision; print('common imports OK')"
python -c "import torch, cupy; assert torch.cuda.is_available(); print('CUDA devices', torch.cuda.device_count(), cupy.cuda.runtime.getDeviceCount())"
python -c "from pathlib import Path; paths = [Path('search_pipeline/models/object_best_model_centernet_conv_tiny_ema_v10.pth'), Path('search_pipeline/models/binary_best_model_conv_small_ema.pth')]; assert all(p.is_file() for p in paths), paths; print('search weights OK')"
python search_pipeline/s-pbsspt.py --help
python -m compileall -q \
  dataset_generation \
  object_detection \
  binary_classification \
  anomaly_detection \
  search_pipeline \
  injection_benchmark
```

Shell 脚本可在 Linux 环境中使用 `bash -n path/to/script.sh` 做静态语法检查。

## core 的候选判定与 S/N

`search_pipeline/d-center-binary-core.py` 的 RFI 统计固定在 393.216 μs、512 通道的全窗口
统计矩阵上：先在单偏振量级上全局 +1（总强度加偏振数）再除以各通道均值（同 binary 预处理，
避免通道均值接近 0 时被放大）。逐时间格通道中位数（平滑约 25 ms）明显抬高的宽带活跃时间格
（如宽于色散延迟的 LPT 脉冲、宽带电平抬升）不参与统计但不屏蔽：通道均值改在其余时间格上重求，
entropy 也只在其余时间格上计算，并在两种时间尺度上各判一次（压缩到最多 4096 点抓慢漂移窄带线，
393.216 μs 不压缩抓毫秒周期的脉冲雷达），任一偏离中位数超过 `rfi_entropy_sigma` 倍稳健标准差（1.4826 MAD）
即标记频率通道。最后用零 DM
显著性、通道占用率和相邻时间格扩展标记时间。消色散输入应用同一归一化和两种掩码。
总强度按 NPOL/POL_TYPE 合成（单偏振或 IQUV 取第 0 路，其余取前两路之和）。坏文件与观测首尾的
补齐段不参与统计，内容按通道从本窗口未被零 DM 判坏的真实采样中随机抽取。
原始数据驻留、窗口和分块、FITS 预读、完全相同切片复用、分批推理及 DLPack 零拷贝保持启用。

binary 对原始切片和 RFI 掩码切片分别判定。两个正类概率均严格大于 `class_threshold`
才保存 candidate。第二次推理只处理第一轮通过的切片，每轮受 `classifier_batch_size` 限制。
双重判定固定启用；`rfi_filter=False` 时两轮使用空掩码。
右图使用掩码切片，坏频率/时间采样在消色散前以对应 coarse channel 的窗口均值替换。

图片文件名增加 `-SNR12.34.jpg` 后缀。S/N 使用右图切片加 1、按通道时间均值归一化后、
显示分位数截断前的全频平均轮廓，计算 `(峰值 - 中位数) / (1.4826 × MAD)`。
同一切片只计算一次并供所有对应候选共享。该值描述整张切片的单采样峰值强度，
噪声估计使用完整轮廓；宽脉冲占据大部分切片时会影响中位数和 MAD。
S/N 仅用于展示；有效噪声估计不足时，文件名使用 `SNRNA`，manifest 使用 `null`。

manifest 保存 `class_score_raw`、`class_score_masked`、两者最小值 `class_score`，以及
`snr` 和方法标识。分类结果按 batch 回传；轮廓很小，总是回传，只有关闭图片输出时才不回传切片。

## DRAFTS 与 AFTER

DRAFTS 负责在观测数据中**寻找和筛选暂现源候选**。当候选 TOA/DM 已经确认后，可以把
后续 FAST burst 裁切、定标、标注复核、能量与偏振分析交给 AFTER。

```text
DRAFTS: search and candidate selection
    -> confirmed TOA / DM
AFTER: reduction, calibration and physical measurements
```

## 引用与许可

如果本仓库对你的研究有帮助，请引用
[DRAFTS 论文](https://arxiv.org/abs/2410.03200)，并在方法部分注明使用的模型版本、
checkpoint、搜索参数和数据格式。

本项目采用 [MIT License](LICENSE)。

---

<div align="center">
  <sub>DRAFTS · Searching for fast radio transients with deep learning</sub>
</div>
