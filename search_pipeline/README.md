<h1 align="center">DRAFTS · 单脉冲搜索</h1>

<p align="center"><strong>在 FAST 观测中进行 GPU 盲搜或固定 DM 搜索。</strong><br>本目录自包含，可独立运行。</p>

<p align="center">
  <img alt="Python 3.10+" src="https://img.shields.io/badge/Python-3.10%2B-3776ab?style=flat-square">
  <img alt="GPU CUDA" src="https://img.shields.io/badge/GPU-CUDA-238636?style=flat-square">
  <img alt="Input PSRFITS" src="https://img.shields.io/badge/Input-PSRFITS-555555?style=flat-square">
</p>

<p align="center"><a href="#盲搜">盲搜</a> · <a href="#固定-dm">固定 DM</a> · <a href="#pbs-批量提交">PBS 批量提交</a> · <a href="#辅助脚本">辅助脚本</a> · <a href="#常见问题">常见问题</a></p>

---

在本目录运行命令。下例使用 Linux、Python 3.10+、NVIDIA GPU 和 CUDA Toolkit 12.6。其他 CUDA 版本请按 [PyTorch](https://pytorch.org/get-started/locally/) 和 [CuPy](https://docs.cupy.dev/en/stable/install.html) 的说明选择对应构建。

```bash
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
python -m pip install cupy-cuda12x
```

从 [Hugging Face](https://huggingface.co/TorchLight/DRAFTS) 下载预训练权重，保留原文件名。盲搜需要两份权重，固定 DM 搜索只需执行到第一个 `curl` 命令。下载后按[清单](models/PUT_WEIGHTS_HERE.txt)核对 SHA-256。

```bash
mkdir -p models
base=https://huggingface.co/TorchLight/DRAFTS/resolve/main
classifier=binary_best_model_conv_small_ema.pth
detector=object_best_model_centernet_conv_tiny_ema_v10.pth
curl -fL "$base/$classifier" -o "models/$classifier"
curl -fL "$base/$detector" -o "models/$detector"
```

按 `源名/日期/` 存放连续编号的 PSRFITS，例如 `./observations/source/date/source_tracking-M01_0001.fits`。两种搜索都支持 2 位和 8 位数据，通道数须为 512 的整数倍。程序按 `-M01_` 等波束标识分组，跳过文件名含 `_N_`、`_W_` 或 `_F_` 的文件。

盲搜用 `OBSFREQ`、`OBSBW` 和 `NCHAN` 构造频率轴，固定 DM 搜索读取 `DAT_FREQ`。接入 GBT 等其他望远镜的数据时，先核对文件名、频率轴、采样间隔 `TBIN` 和偏振排列，再用已知脉冲验证到达时间和 DM。

## 盲搜

色散量（DM）未知时，编辑 [`d-center-binary-gate.py`](d-center-binary-gate.py) 底部的配置。该入口分配任务、加载模型并调用 GPU 搜索核 [`d-center-binary-core.py`](d-center-binary-core.py)。

```mermaid
flowchart LR
    A["PSRFITS"] --> B["RFI 掩码与多 DM 消色散"]
    B --> C["CenterNet 在时间–DM 图上定位"]
    C --> D["ConvNeXt 复核原始与掩码时频图"]
    D --> E["候选清单与诊断图"]
```

### 设置观测和模型

将 `data_path` 指向直接包含 FITS 的观测目录，`save_base` 指向本次搜索的输出根目录。`beam_filter` 默认为 `'all'`。下例只搜索 M01。

```python
data_path   = './observations/source/date'
beam_filter = 'M01'
save_base   = './runs/blind'
log_file    = './blind.log'
```

> [!WARNING]
> 每次新搜索请使用独立的 `save_base` 和 `log_file`。入口会跳过日志中已完成的任务。整波束任务会先清空该波束的输出目录，按文件分段的任务会向候选清单追加记录。

下列配置对应公开权重。使用自训权重时，同时调整模型名称和路径。

```python
detector_type   = 'centernet_conv_tiny'
detector_ckpt   = './models/object_best_model_centernet_conv_tiny_ema_v10.pth'
classifier_name = 'convnext_small'
classifier_ckpt = './models/binary_best_model_conv_small_ema.pth'
```

### 配置搜索并运行

在入口底部的 `ProcessConfig(...)` 中设置下列参数。DM 的单位为 pc cm⁻³。

| 参数 | 入口默认值 | 用法 |
| --- | --- | --- |
| `dm_min`、`dm_range`、`dm_step` | `0`、`4096`、`1` | 依次为起点、区间宽度和步长。搜索区间为 `[dm_min, dm_min + dm_range)`，试探数 `dm_range / dm_step` 须为 1024 的正整数倍 |
| `dm_threshold`、`det_prob` | `10`、`0.45` | 候选 DM 和 CenterNet 置信度须分别高于这两个阈值 |
| `block_size` | `4096` | 每张检测图覆盖的搜索采样点数，取 512 的正整数倍 |
| `time_factor` | `8` | 搜索采样间隔为 `49.152 µs × time_factor`，默认 393.216 µs。搜索间隔和 RFI 统计间隔（393.216 µs）均须为 `TBIN` 的整数倍 |
| `section_num` | `32` | 任务总段数。单卡一次跑完全部任务时设为 `1` |
| `rfi_filter`、`rfi_zero_dm_filter` | `True`、`False` | 默认屏蔽受射频干扰（RFI）影响的通道。两项均为 `True` 时还会屏蔽零 DM 干扰时段 |

运行第 0 段。`CUDA_VISIBLE_DEVICES` 选择 GPU，脚本后的数字指定从 0 开始的段号。

```bash
CUDA_VISIBLE_DEVICES=0 python d-center-binary-gate.py 0
```

### 查看盲搜结果

原始和掩码时频图的正类概率都大于 0.5 时，程序将候选写入 `save_base/源名/CentData/日期/波束/`。JPG 展示诊断图，NPY 保存时间–DM 数组。按下例将各波束的 `candidate_manifest.jsonl` 汇总为 CSV。

```bash
python c-manifest-summary.py --root ./runs/blind --csv ./candidates.csv
```

- `signal_mjd` 是候选到达时间（MJD），`toa_sec` 是相对当前处理块起点的秒数。`dm`、`det_score`、`class_score` 分别给出色散量、检测置信度和两次分类中较低的正类概率。
- `freq_slice` 的 `0`、`1`、`2` 分别表示全带、低半带和高半带。同一脉冲可触发多条记录，按 `signal_mjd` 和 `dm` 交叉核对，再用 `jpg_path` 和 `npy_path` 查看候选。
- `snr` 是掩码时频切片全频平均轮廓的峰值信噪比，同一切片的候选共用该值。
- 示例中的 `blind_bad_fits.log` 记录读取失败并用窗口内采样补齐的文件。

## 固定 DM

已知目标 DM 或需要复查盲搜候选时，编辑 [`d-dm-time.py`](d-dm-time.py) 底部的 `ProcessConfig(...)` 和路径。程序按指定 DM 消色散，再对各时间尺度的时频切片分类。模型只需配置 `classifier_name` 和 `classifier_ckpt`，默认使用与盲搜相同的 ConvNeXt Small 分类器。

| 参数 | 入口默认值 | 用法 |
| --- | --- | --- |
| `DM` | `1376.5` | 填入目标的非负 DM，单位为 pc cm⁻³ |
| `prob` | `0.6` | 保留正类概率大于或等于该值、峰值落在真实观测内的切片 |
| `down_sampling_rate_list` | `(8,)` | 按原始采样间隔的正整数倍做时间平均。多尺度示例为 `(8, 16)` |
| `section_num` | `32` | 任务总段数。设为 `1` 时第 0 段覆盖全部任务 |

程序按文件名末尾的四位编号换算时间，默认搜索 M01。设置观测目录 `data_path` 和独立输出目录 `save_base` 后，运行第 0 段。

```python
data_path   = './observations/source/date'
save_base   = './runs/fixed'
beam_filter = 'M01'
```

```bash
CUDA_VISIBLE_DEVICES=0 python d-dm-time.py 0
```

输出位于 `save_base/源名/CalData/日期/波束/倍率/`。倍率 8 对应 `0008/`。JPG 文件名末尾是相对编号 `0001` 文件起点的峰值时间（秒），NPY 保存归一化时频图。

## PBS 批量提交

为单个目标保留配置时，可在本目录复制通用入口，命名为 `d-center-binary-gate-<target>.py` 或 `d-dm-time-<target>.py`，只改底部配置。这两种文件名已列入 `.gitignore`。

用 `section_num` 设置总段数。仅有一个波束任务且 FITS 直接位于输入目录时，程序按连续文件分段并补读色散余量。其他情况按整波束分配。

批量扫描多个目录时，两个入口都可设 `data_path = None` 并填写 `data_paths`。固定 DM 还可用 `data_paths_file` 逐行列出目录。盲搜可用 [`c-manifest-build.py`](c-manifest-build.py) 预先扫描观测，生成任务清单。

```bash
python c-manifest-build.py --data-path ./observations --beam-filter all --output ./tasks.json
```

使用清单时，在盲搜入口设置 `data_path = None` 和 `task_manifest = './tasks.json'`。入口优先读取已有清单，波束由生成清单时的 `--beam-filter` 决定。直接扫描 `data_paths` 时设 `task_manifest = None`。

[`s-pbsspt.py`](s-pbsspt.py) 从入口读取总段数，均分给单 GPU 作业。`--nodes 1:8,2:8` 在两个节点上各安排 8 个作业，32 段时每个作业分到 2 段。`--workers-per-gpu` 限制每张卡并发的搜索进程数，默认 `1`，下例盲搜用 `2` 并行处理两段。

```bash
python s-pbsspt.py --script d-center-binary-gate.py --nodes 1:8,2:8 --workers-per-gpu 2 --job-name blind --dry-run
python s-pbsspt.py --script d-dm-time.py --nodes 1:2 --job-name fixed --dry-run
```

按集群资源调整 `--nodes` 和 `--conda-env`（默认 `pytorch`）。检查 `pbsspt/` 下生成的 PBS 文件后，去掉所选命令的 `--dry-run` 即可通过 `qsub` 提交。

## 辅助脚本

- `t-blind-section.py` 和 `t-blind-batch.sh` 用于无 PBS 的单机盲搜测试，分别支持单段命令行配置和多卡批处理。
- `t-binary-bench.sh` 比较 Tiny 和 Small 分类器的固定 DM 搜索结果，默认 `CLEAN_OUTPUT=1` 会清理对应任务的输出。
- `c-data-check.py` 将每组 5 个 8 位 FITS 画成瀑布图。`c-manifest-summary.py` 可用 `--json` 另存候选清单。
- `extract_xz.sh` 可按目录或文件列表解压 `.fits.xz`，`search_xzdata/fixed_dm_runner.py` 执行单段固定 DM 搜索。

[`search_xzdata/run_fixed_dm_xz.sh`](search_xzdata/run_fixed_dm_xz.sh) 用 `XZ_SEARCH_ROOT` 指定工作目录，`XZ_SEARCH_MANIFEST` 指向以下表头的 TSV 清单。
```text
unit_id	obs_id	beam	source_dir	prefix	expected_files	sections
```
`list` 列出任务，`start <unit_id>` 解压并提交 PBS 搜索，`status <unit_id>` 查看进度。`discard-empty <unit_id>` 仅清理已全部成功、处于 `WAIT_TOA` 且无 JPG 或 NPY 的任务暂存目录，保留原始压缩文件。

## 常见问题

| 现象 | 检查与处理 |
| --- | --- |
| CUDA OOM | 先将 `--workers-per-gpu` 降至 `1`。盲搜仍超显存时可分区间搜索，每个区间的 `dm_range / dm_step` 须为 1024 的正整数倍 |
| 盲搜显示 `0 pending` | 核对 `data_path`、波束和段号。已完成的任务会按 `log_file` 跳过，新搜索使用独立日志和输出目录 |
| 加载检测器时出现 `KeyError` | 将 `detector_type` 设为 `centernet_conv_tiny` 或 `centernet_conv_small` |
| 提交器读不到总段数 | 入口中只保留一行 `section_num = N,`，将 `N` 换成正整数并保留逗号 |
| 部分段没有任务 | 按整波束分配时，`section_num` 大于波束任务数会产生空段。将段数调到任务数以内 |
| `cupy` 导入或 CUDA 初始化失败 | 核对驱动与 CUDA Toolkit 版本，CUDA 12.x 环境安装 `cupy-cuda12x` |
| `models/` 缺少权重 | 按上方下载命令获取分类器，盲搜还需检测器。从本目录运行并核对权重路径 |
| 加载权重时参数形状不匹配 | 核对 `detector_type` 和 `classifier_name`，选择与各自权重一致的骨干网络 |

---

<p align="center"><sub>DRAFTS · 从 FAST 观测到单脉冲候选</sub></p>
