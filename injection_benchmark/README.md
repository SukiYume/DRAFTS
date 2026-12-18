<h1 align="center">DRAFTS · 受控注入评估</h1>

<p align="center"><strong>把已知脉冲注入同一段 FAST 背景，比较 DRAFTS 与 PRESTO 的探测结果。</strong><br>本目录可独立运行。</p>

<p align="center">
  <img alt="Python 3.10+" src="https://img.shields.io/badge/Python-3.10%2B-3776ab?style=flat-square">
  <img alt="Input PSRFITS" src="https://img.shields.io/badge/Input-PSRFITS-555555?style=flat-square">
  <img alt="Baseline PRESTO" src="https://img.shields.io/badge/Baseline-PRESTO-9a6700?style=flat-square">
</p>

<p align="center"><a href="#评估流程">评估流程</a> · <a href="#安装与权重">安装与权重</a> · <a href="#生成注入数据">生成注入数据</a> · <a href="#注入信号模型">注入信号模型</a> · <a href="#搜索与对照">搜索与对照</a> · <a href="#结果解读">结果解读</a></p>

---

## 评估流程

`generate_injections.py` 生成带真值的 8 位与 2 位 FITS。DRAFTS 和 PRESTO 分别搜索同一批数据，将候选聚类为事件，再与注入真值一对一匹配。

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

在本目录使用 Python 3.10+。DRAFTS 搜索需要匹配 CUDA 的 PyTorch、torchvision 和 CuPy。下例使用 CUDA 12。

```bash
python -m pip install -r requirements.txt
python -m pip install cupy-cuda12x
```

从 [Hugging Face](https://huggingface.co/TorchLight/DRAFTS) 下载 [CenterNet 检测器](https://huggingface.co/TorchLight/DRAFTS/resolve/main/object_best_model_centernet_conv_tiny_ema_v10.pth) 和 [ConvNeXt Small 分类器](https://huggingface.co/TorchLight/DRAFTS/resolve/main/binary_best_model_conv_small_ema.pth)，保留原文件名，放入 `search_runtime/models/` 并按[权重清单](search_runtime/models/PUT_WEIGHTS_HERE.txt)核对 SHA-256。复用已有权重时，可用 `DETECTOR_CKPT` 和 `CLASSIFIER_CKPT` 指定绝对路径。相对路径从 `search_runtime/` 解析。

[PRESTO](https://github.com/scottransom/presto) 对照需要 `rfifind`、支持 `-cuda` 的 `prepsubband` 和 `single_pulse_search.py`。运行前确认三个程序在当前环境中可用，并为消色散时间序列预留临时空间。

```bash
command -v rfifind prepsubband single_pulse_search.py
```

## 生成注入数据

选择直接包含连续 `*-M01_????.fits` 的 8 位双偏振背景目录，各文件的观测参数须一致。下例使用编号 0011 至 0014 的文件，可先追加 `--dry-run` 检查输入和抽样真值。

```bash
python generate_injections.py --background-dir /path/to/background_fits \
  --file-first 11 --file-last 14 --count 4 --output-root ./simdata --run-label demo
```

`simdata/demo_raw8/` 和 `simdata/demo_packed2/` 各自包含 FITS、配置 `run_config.json` 和真值清单 `truth_manifest.jsonl`。只生成 8 位文件可加 `--no-packed2`。

| 生成参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--file-first`、`--file-last` | `11`、`279` | 首尾编号都包含在内，生成完整长度的 FITS 前先估算磁盘空间 |
| `--count`、`--seed` | `512`、`20260613` | 注入次数与随机种子 |
| `--dm-range` | `100 2000` | 注入 DM 的上下限，单位为 pc cm⁻³ |

## 注入信号模型

[`signal_injection.py`](signal_injection.py) 在原始采样网格上积分脉冲轮廓。[`generate_injections.py`](generate_injections.py) 将信号叠加到双偏振背景并记录真值。

| 物理量或输出 | 定义 |
| --- | --- |
| 参考时刻 | `highest_freq_toa_global_raw_sample` 是最高频通道 `f_max` 的参考到达采样号 `n₀`，从所选首个 FITS 的起点计数 |
| 色散 | `n(f) = n₀ + K_DM × DM × (f⁻² − f_max⁻²) / Δt`。`K_DM = 4.15e3` s MHz² pc⁻¹ cm³，频率用 MHz，DM 用 pc cm⁻³，采样间隔 `Δt` 用秒 |
| 频谱 | 高斯包络的标准差为 `bandwidth_mhz_fwhm / √(8 ln 2)`，可叠加余弦闪烁调制 |
| 时间轮廓 | 无散射或散射很弱时用高斯。其余情况用高斯与单边指数尾卷积的 ex-Gaussian，按通道归一化峰值。散射时标 `τ(f) = τ(1 GHz) × (f / 1000 MHz)⁻⁴` |
| `fluence_snr` | 量化前的理想匹配滤波信噪比。以白化时频模板的 L2 范数 `template_l2_norm` 定标，`per_channel_peak_snr = fluence_snr / template_l2_norm` |
| `raw8` | 对两路偏振分别随机舍入信号增量，与背景相加后限幅到 `[0, 255]` |
| `packed2` | 将两路 8 位数据求和，按每个频率通道的三个四分位点量化为 0–3 级，每字节打包 4 个值 |

## 搜索与对照

两个脚本依次接收输入目录和输出目录，也可用 `DATA_PATH`、`OUTPUT_DIR` 设置。默认输入为 `simdata/demo_raw8/`。评估 2 位数据时，两条命令都使用 `./simdata/demo_packed2`。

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
| PRESTO | `DM_MIN=100`、`DM_MAX=2000`、`DM_STEP=1` | 默认搜索 100 至 2000 pc cm⁻³，包含上界 |
| PRESTO | `THRESHOLD=3`、`WORKERS=1` | 单脉冲阈值与并行任务数，`PRESTO_SCRATCH_ROOT` 默认指向输出目录的 `scratch/` |

> [!IMPORTANT]
> 每套数据、参数和模型使用独立输出目录。CenterNet 检测到已有候选清单时会停止。PRESTO 会跳过同时存在事件文件和状态文件的任务。核对每个任务的状态与搜索覆盖范围后再比较召回率。

## 结果解读

- **DRAFTS** 的分段候选见 `candidate_manifests/`。`analysis/` 下的 `summary_metrics.json`、`matches.csv` 和 `false_positives.csv` 分别给出汇总指标、真值匹配和误报。
- **PRESTO** 的事件见 `events/`，汇总见 `aggregate/summary.csv` 和 `run_summary.json`。部分任务失败时也可能生成汇总，请结合 `status/` 核对实际完成范围。

复用 PRESTO 搜索结果时，用 [`export_threshold_data.py`](presto_runtime/export_threshold_data.py) 导出事件和真值摘要，[`sweep_thresholds.py`](presto_runtime/sweep_thresholds.py) 离线重算各阈值指标，[`finalize_existing_run.py`](presto_runtime/finalize_existing_run.py) 核对原阈值的统计并补齐图表和汇总。

两条路径的默认时间容差均为 30 ms。探测统计允许 DM 误差最大为 60 pc cm⁻³，严格定位的上限为 25 pc cm⁻³。比较召回率时请核对量化方式、DM 网格和搜索覆盖范围。

多批实验用 `run_campaign.py` 组织，`aggregate_results.py` 汇总统计。`--generate-only` 只生成数据，`--search-only` 复用已有数据。搜索后保留注入 FITS 需加 `--keep-injected-fits`。

---

<p align="center"><sub>DRAFTS · 同一批注入数据，两条独立搜索路径</sub></p>
