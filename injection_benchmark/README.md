<h1 align="center">DRAFTS · Injection Benchmark</h1>

<p align="center">
  <strong>受控 FRB 注入基准：raw8 / packed2 生成、DRAFTS 搜索评估、跨批汇总与 PRESTO 盲搜对照</strong><br>
  基于真实 FAST 背景定量测量召回率、定位误差、误报率及 2-bit 量化损失，目录整体可独立部署运行。
</p>

<p align="center">
  <img alt="Python 3.10+" src="https://img.shields.io/badge/Python-3.10%2B-3776ab">
  <img alt="CuPy + PyTorch" src="https://img.shields.io/badge/Runtime-CuPy%20%2B%20PyTorch-ee4c2c">
  <a href="https://huggingface.co/TorchLight/DRAFTS"><img alt="Models" src="https://img.shields.io/badge/HuggingFace-Models-ffb000"></a>
  <a href="../LICENSE"><img alt="MIT" src="https://img.shields.io/badge/License-MIT-blue"></a>
</p>

<p align="center">
  <a href="#overview">Overview</a> ·
  <a href="#workflow">Workflow</a> ·
  <a href="#installation">Installation</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#presto-baseline">PRESTO baseline</a> ·
  <a href="#configuration">Configuration</a>
</p>

---

## Overview

本目录实现 DRAFTS 搜索链路的端到端受控注入评估体系，自带完整的 `search_runtime/`（含同步的模型定义与基准搜索核）和 `presto_runtime/`（PRESTO 盲搜对照），不依赖仓库其他目录即可独立运行。注入采用 5 维 Latin-hypercube 分层采样与白化二维模板 L2 范数定标（`fluence_snr`），候选评估先做直径约束的事件聚类，再用二分图最大基数最小代价一对一匹配计算召回与误报。

| 路径 | 职责 |
| --- | --- |
| `run_campaign.py` | 注入评估主控脚本，支持完整流水线、`--generate-only` 与 `--search-only` |
| `generate_injections.py` | 向全长 FAST FITS 注入模拟暂现源，生成 raw8 与 2-bit packed2 数据及 `truth_manifest.jsonl`；与 `dataset_generation/generate_injections.py` 逐字同步 |
| `signal_injection.py` | 统一时频注入模型（支持单脉冲、多子脉冲与闪烁调制、箱内积分、白化二维模板 L2 定标、亚 LSB 无偏 8-bit 舍入与 2-bit 量化）；与 `dataset_generation/signal_injection.py` 逐字同步 |
| `launch_search.py` | 将单个注入目录按 GPU 切分为多 section 并行调用 `search_runtime/t-blind-section.py` |
| `evaluate_results.py` | 候选事件聚类、全局一对一真值匹配、误差统计与单批召回曲线/热图 |
| `aggregate_results.py` | 跨批次合并单批结果，生成全参数二维 recall / precision_proxy 热图与量化损失图 |
| `matching.py` | DRAFTS 与 PRESTO 共用的稀疏二分图最大基数最小代价匹配 |
| `search_runtime/` | 注入基准搜索运行时；`binary_model.py`、`centernet_model.py`、`centernet_eval.py` 与上游训练目录保持逐字同步 |
| `presto_runtime/` | PRESTO 盲搜单脉冲基线（`run_search.py`）、阈值包导出（`export_threshold_data.py`）、离线阈值扫描（`sweep_thresholds.py`）与断点收尾（`finalize_existing_run.py`） |

## Workflow

```mermaid
flowchart LR
    A["FAST Background FITS"] --> B["generate_injections.py<br/>raw8 + packed2 + truth"]
    B --> C["launch_search.py<br/>DRAFTS search_runtime"]
    C --> D["evaluate_results.py<br/>Event Clustering + Matching"]
    D --> E["aggregate_results.py<br/>Heatmaps + Summary"]
    B --> F["presto_runtime/run_search.py<br/>PRESTO Blind Baseline"]
    F --> G["export_threshold_data.py<br/>sweep_thresholds.py"]
```

## Installation

安装本目录 Python 依赖及匹配节点 CUDA 版本的 CuPy：

```bash
python -m pip install -r requirements.txt
python -m pip install cupy-cuda12x
```

下载默认检测器与分类器权重放入 `search_runtime/models/`（文件名与校验说明见 `search_runtime/models/PUT_WEIGHTS_HERE.txt`）：

```bash
mkdir -p search_runtime/models
curl -fL -o search_runtime/models/object_best_model_centernet_conv_tiny_ema_v10.pth https://huggingface.co/TorchLight/DRAFTS/resolve/main/object_best_model_centernet_conv_tiny_ema_v10.pth
curl -fL -o search_runtime/models/binary_best_model_conv_small_ema.pth https://huggingface.co/TorchLight/DRAFTS/resolve/main/binary_best_model_conv_small_ema.pth
```

## Quick start

### 单目录搜索与评估

同一份注入目录包含 `*.fits` 和 `truth_manifest.jsonl`，两条命令分别将统计写到 `analysis/summary_metrics.json` 与 `run_summary.json`。使用新的输出目录可保持各次运行相互独立。

```bash
python generate_injections.py --background-dir /path/to/rawdata --output-root simdata --run-label demo --count 64
GPUS=0,1 bash run_centernet.sh simdata/demo_raw8 results/centernet_demo
GPUS=0 WORKERS=1 bash run_presto.sh simdata/demo_raw8 results/presto_demo
```

两个脚本都接受 `DATA_PATH`、`OUTPUT_DIR`、`GPUS`、`DM_MIN`、`DM_STEP`。CenterNet 还可设 `DETECTOR_CKPT`、`CLASSIFIER_CKPT`、`DET_PROB`、`CLASS_THRESHOLD`、`DM_RANGE`、`TIME_FACTOR` 和 `BLOCK_SIZE`。相对权重路径从 `search_runtime/` 解析。每段独立输出候选清单。评估按块首文件的全局编号和块内原始采样偏移还原到达时间，再聚类并做一对一匹配。

PRESTO 使用支持 `-cuda` 的 `prepsubband`，另可设 `DM_MAX`、`THRESHOLD` 和 `PRESTO_SCRATCH_ROOT`。单批模式从真值读取每文件采样数和时间分辨率。搜索失败时进程返回非零，已完成部分单独统计。

### 1. 生成可复用的注入数据（`--generate-only`）

```bash
python run_campaign.py --background-dir /path/to/rawdata --work-root ./runs --sim-root ./simdata --truth-root ./truth_archive --run-label my_injection_10000 --batches 20 --count-per-batch 500 --gpu-num 8 --gpu-ids 0,1,2,3,4,5,6,7 --generate-only --keep-injected-fits
```

单独验证单批注入可使用 `python generate_injections.py --background-dir /path/to/rawdata --output-root ./simdata --run-label demo001 --count 64 --dry-run`。

### 2. 复用注入数据执行搜索与评估（`--search-only`）

```bash
python run_campaign.py --work-root ./runs --sim-root ./simdata --truth-root ./truth_archive --run-label my_injection_10000 --batches 20 --count-per-batch 500 --search-only --overwrite-search --runtime-dir ./search_runtime --gpu-num 8 --gpu-ids 0,1,2,3,4,5,6,7 --detector-type centernet_conv_tiny --detector-ckpt models/object_best_model_centernet_conv_tiny_ema_v10.pth --classifier-ckpt models/binary_best_model_conv_small_ema.pth --classifier-model-name convnext_small --class-block-size 512 --classifier-batch-size 64 --source-dm-tolerance 60 --source-time-tolerance-ms 30 --poll-seconds 30
```

如需手动复算单批分析或跨批汇总，可分别运行 `evaluate_results.py` 与 `aggregate_results.py`。默认路径可通过环境变量 `INJECTION_BENCHMARK_ROOT`、`INJECTION_WORK_ROOT`、`INJECTION_SIM_ROOT`、`INJECTION_TRUTH_ROOT` 覆盖。

## PRESTO baseline

PRESTO 对照要求环境中可调用 `rfifind`、`prepsubband` 与 `single_pulse_search.py`，并配置具有足够临时空间的 `--scratch-root`（或环境变量 `PRESTO_SCRATCH_ROOT`）。每个待搜 FITS 默认附带左右各 1 个上下文文件以覆盖高 DM 延迟，消色散后裁回中心 FITS 计分。

完整盲搜命令：

```bash
cd presto_runtime
python run_search.py --run-label my_injection_10000 --sim-root ../simdata --truth-root ../truth_archive --output-root ./results/presto_blind --scratch-root /path/to/presto_scratch --mode blind --batches 0-19 --quantizations raw8,packed2 --workers 8 --gpu-ids 0,1,2,3,4,5,6,7 --search-all-files --dm-min 100 --dm-max 2000 --dm-step 1 --dm-block-size 300 --nsub 1024 --retry-nsub 4096 --numout 131072 --context-left-files 1 --context-right-files 1 --crop-dat-to-center --downsamp 1 --rfifind-time 1 --xargs-chunk 408 --xargs-procs 12 --maxwidth 2 --threshold 3.0 --source-dm-tolerance 60 --source-time-tolerance-ms 30 --event-dedup-dm-tolerance 60 --event-dedup-time-tolerance-ms 30 --overwrite
```

完成后可导出紧凑阈值扫描包并离线重算多个 sigma 阈值（若后处理中断，可用 `finalize_existing_run.py` 校验并补齐 `run_summary.json`）：

```bash
python export_threshold_data.py --result-root ./results/presto_blind --output-dir ./results/presto_blind/threshold_sweep_package --source-dm-tolerance 60 --source-time-tolerance-ms 30
python sweep_thresholds.py --package-dir ./results/presto_blind/threshold_sweep_package --output-dir ./results/presto_blind/threshold_sweeps --thresholds 3,5,7 --source-dm-tolerance 60 --source-time-tolerance-ms 30 --localize-dm-tolerance 25 --localize-time-tolerance-ms 30
python finalize_existing_run.py --result-root ./results/presto_blind --package-dir ./results/presto_blind/threshold_sweep_package --threshold-sweep-dir ./results/presto_blind/threshold_sweeps --threshold 3
```

## Configuration

### 注入物理参数分布

| 参数 | 范围 | 抽样分布 |
| --- | --- | --- |
| `dm_pc_cm3` | `[100, 2000]` pc cm$^{-3}$ | Latin-hypercube 分层均匀 |
| `fluence_snr` | `[3, 100]` $\sigma$ | Latin-hypercube 分层对数均匀（白化二维模板理想匹配滤波 S/N） |
| `width_ms_fwhm` | `[1, 20]` ms | Latin-hypercube 分层对数均匀 |
| `bandwidth_mhz_fwhm` | `[50, 500]` MHz | Latin-hypercube 分层对数均匀 |
| `scattering_ms_at_1ghz` | `0`（15%）或 `[0.03, 10]` ms | 其余 85% Latin-hypercube 分层对数均匀，$\tau \propto f^{-4}$ |
| `center_freq_mhz` | 观测频带 | 均匀分布，有限带宽截断带外尾部 |

### 关键运行参数

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--batches` / `--count-per-batch` | `20` / `500` | 批次数与每批注入数 |
| `--det-prob` / `--class-threshold` | `0.30` / `0.5` | CenterNet 检测阈值与 ConvNeXt 分类阈值 |
| `--class-block-size` | `512` | 分类窗口的搜索采样数 |
| `--dm-min` / `--dm-range` / `--dm-step` | `0` / `2048` / `0.5` | CenterNet 的 DM 起点、物理跨度和步长。跨度除以步长须为 1024 的正整数倍 |
| `--dm-tolerance` / `--time-tolerance-ms` | `25.0` / `30.0` | 严格定位容差 |
| `--source-dm-tolerance` / `--source-time-tolerance-ms` | `60.0` / `30.0` | 源级关联容差（用于 recall 计入与误报排除） |

真实背景包含天体暴发与 RFI，未匹配到注入源的检测事件会统一计入 `false_positive_count`，因此 `precision_proxy` 混入了背景真实信号与算法误报，解读时需与 recall 结合分析。

---

<p align="center"><sub>DRAFTS Injection Benchmark · Controlled raw8/packed2 recall and PRESTO baseline evaluation</sub></p>
