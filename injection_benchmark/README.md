<h1 align="center">DRAFTS · 受控注入评估</h1>

<p align="center"><strong>把已知脉冲注入同一段 FAST 背景，比较 DRAFTS 与 PRESTO 的探测结果。</strong></p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.11-3776ab?style=flat-square">
  <img alt="Input PSRFITS" src="https://img.shields.io/badge/Input-PSRFITS-555555?style=flat-square">
  <img alt="Baseline PRESTO" src="https://img.shields.io/badge/Baseline-PRESTO-9a6700?style=flat-square">
</p>

<p align="center"><a href="#评估流程">评估流程</a> · <a href="#安装与权重">安装与权重</a> · <a href="#生成注入数据">生成注入数据</a> · <a href="#搜索与对照">搜索与对照</a> · <a href="#结果解读">结果解读</a> · <a href="#独立运行与同步">独立运行与同步</a></p>

---

## 评估流程

`generate_injections.py` 生成带真值的 8 位与 2 位 FITS。两条搜索路径各自生成候选，评估时先聚类，再将事件与注入真值一对一匹配。探测统计和严格定位统计使用不同的 DM 容差。

```mermaid
flowchart LR
    A["M01 背景与注入参数"] --> B["raw8 或 packed2"]
    B --> C["CenterNet 与分类器"]
    B --> D["PRESTO 盲搜"]
    C --> E["事件聚类与真值匹配"]
    D --> E
    A --> F["注入真值"]
    F --> E
    E --> G["召回率、定位误差与误报"]
```

## 安装与权重

在本目录使用 Python 3.11。DRAFTS 搜索需要匹配 CUDA 的 PyTorch、torchvision 和 CuPy。下例使用 CUDA 12。

```bash
python -m pip install -r requirements.txt
python -m pip install cupy-cuda12x
```

将 `object_best_model_centernet_conv_tiny_ema_v10.pth` 和 `binary_best_model_conv_small_ema.pth` 放入 `search_runtime/models/`，参见[权重说明](search_runtime/models/PUT_WEIGHTS_HERE.txt)。`DETECTOR_CKPT` 和 `CLASSIFIER_CKPT` 的相对路径从 `search_runtime/` 解析。

PRESTO 对照需要 `rfifind`、支持 `-cuda` 的 `prepsubband` 和 `single_pulse_search.py`。运行前确认三个程序在当前环境中可用，并为消色散时间序列预留临时空间。

```bash
command -v rfifind prepsubband single_pulse_search.py
```

## 生成注入数据

选择一个直接包含连续 `*-M01_????.fits` 的 8 位双偏振背景目录。所选文件的行数、采样间隔、通道数、偏振和频带等观测参数须一致。下面的短例使用编号 0011 至 0014 的四个文件。可先追加 `--dry-run` 检查文件和抽样真值。

```bash
python generate_injections.py --background-dir /path/to/background_fits \
  --file-first 11 --file-last 14 --count 4 --output-root ./simdata --run-label demo
```

`simdata/demo_raw8/` 和 `simdata/demo_packed2/` 各自包含 FITS、`run_config.json` 和 `truth_manifest.jsonl`。每条真值记录含注入编号、文件、DM、高频端到达采样点和时间分辨率。只生成 8 位文件可加 `--no-packed2`。

| 生成参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--file-first`、`--file-last` | `11`、`279` | 首尾编号都包含在内，生成完整长度的 FITS 前先估算磁盘空间 |
| `--count`、`--seed` | `512`、`20260613` | 注入次数与随机种子 |
| `--dm-range` | `100 2000` | 注入 DM 的上下限，单位为 pc cm⁻³ |

## 搜索与对照

两个脚本的前两个参数分别为输入目录和输出目录，也可用 `DATA_PATH`、`OUTPUT_DIR` 设置。默认输入为 `simdata/demo_raw8/`。比较量化方式时，将两条命令的输入一起切换到 `demo_packed2/`，并分别指定空输出目录。

```bash
GPUS=0 bash run_centernet.sh ./simdata/demo_raw8 ./results/demo_center
GPUS=0 WORKERS=1 bash run_presto.sh ./simdata/demo_raw8 ./results/demo_presto
```

| 入口 | 环境变量及默认值 | 运行含义 |
| --- | --- | --- |
| 两者 | `GPUS=0` | 逗号分隔的 GPU 编号。CenterNet 每张卡启动一个分段 |
| CenterNet | `DM_MIN=0`、`DM_RANGE=2048`、`DM_STEP=0.5` | 区间为 [0, 2048)，宽度与步长之比须为 1,024 的正整数倍，入口 DM 门限为 90 |
| CenterNet | `DET_PROB=0.30`、`CLASS_THRESHOLD=0.5` | 检测和二分类阈值 |
| CenterNet | `TIME_FACTOR=8`、`BLOCK_SIZE=4096` | 每个搜索采样为 393.216 µs，每块 4,096 个搜索采样 |
| PRESTO | `DM_MIN=100`、`DM_MAX=2000`、`DM_STEP=1` | 盲搜包含上界，步长须为有限正数，上限须大于等于下限 |
| PRESTO | `THRESHOLD=3`、`WORKERS=1` | 单脉冲阈值与并行任务数，`PRESTO_SCRATCH_ROOT` 默认指向输出目录的 `scratch/` |

> [!IMPORTANT]
> 每套数据、参数和模型使用独立输出目录。CenterNet 检测到已有候选清单时会停止。PRESTO 会跳过同时存在事件文件和状态文件的任务。核对每个任务的状态与搜索覆盖范围后再比较召回率。

## 结果解读

- **DRAFTS** 通过 `launch_search.py` 保存每段的 `candidate_manifests/*.jsonl`，包装脚本关闭 NPY 和绘图输出。`evaluate_results.py` 根据块首文件和块内采样偏移恢复全局到达时间，写出 `analysis/summary_metrics.json`、`matches.csv`、`false_positives.csv` 及分箱召回表。
- **PRESTO** 通过 `presto_runtime/run_search.py` 从真值读取每文件采样数和时间分辨率。检查 `status/`、`events/`、`aggregate/summary.csv` 与 `run_summary.json`。存在失败任务时仍可能得到部分汇总，需同时检查退出状态。
- 两条路径采用相同的**匹配口径**，默认源级 DM 容差为 60 pc cm⁻³，严格定位 DM 容差为 25 pc cm⁻³，时间容差为 30 ms。比较时记录量化方式、搜索网格及实际完成的文件范围。

多批实验使用 `run_campaign.py` 组织批次和真值归档，`aggregate_results.py` 汇总各批统计。`--generate-only` 和 `--search-only` 分别用于生成与复用数据。需要保留完整注入 FITS 时使用 `--keep-injected-fits`。

## 独立运行与同步

`signal_injection.py` 和 `generate_injections.py` 来自 `dataset_generation/`。`search_runtime/` 内的搜索核与 `search_pipeline/` 逐字同步，gate 复用相同的模型加载和分段函数。检测模型与解码器来自 `object_detection/`，分类模型来自 `binary_classification/`。运行时均使用本目录副本。

---

<p align="center"><sub>DRAFTS · 同一批注入数据，两条独立搜索路径</sub></p>
