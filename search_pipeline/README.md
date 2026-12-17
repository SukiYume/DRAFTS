<h1 align="center">search_pipeline</h1>

<p align="center">
  <b>面向 FAST PSRFITS 观测数据的独立 GPU 单脉冲搜索 runtime</b>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/CUDA-CuPy%20%2B%20PyTorch-76B900?style=flat-square&logo=nvidia&logoColor=white" alt="CUDA">
  <img src="https://img.shields.io/badge/Detector-CenterNet%20ConvNeXt-EE4C2C?style=flat-square" alt="Detector">
</p>

<p align="center">
  <a href="#项目简介">项目简介</a> ·
  <a href="#环境安装">环境安装</a> ·
  <a href="#快速开始">快速开始</a> ·
  <a href="#盲搜与输出说明">盲搜与输出说明</a> ·
  <a href="#fixed-dm-与压缩数据批处理">Fixed-DM 与压缩数据批处理</a> ·
  <a href="#pbs-提交与排错">PBS 提交与排错</a>
</p>

---

## 项目简介

`search_pipeline` 是一套可独立拷贝至计算节点运行的 FAST 单脉冲搜索 runtime，默认链路为 CenterNet ConvNeXt-Tiny detector v10 + ConvNeXt-Small binary classifier。目录内置完整的盲搜核心、固定 DM 搜索、压缩 `.fits.xz` 批处理控制器、PBS 提交器、任务清单工具、模型定义副本以及依赖清单。

```mermaid
flowchart LR
    FITS["PSRFITS 原始整数<br/>(2-bit / 8-bit)"] -->|"GPU 解包与偏振合成"| RFI["带通归一化与 RFI 掩码<br/>(双尺度有界方差 / 零 DM 否决)"]
    RFI -->|"窗口和 + 原始分辨率消色散"| DET["CenterNet 候选检测<br/>(全带 / 低半带 / 高半带)"]
    DET -->|"原始 + 掩码双切片"| CLS["ConvNeXt binary 分类"]
    CLS -->|"通过双阈值"| OUT["JPG / NPY / candidate_manifest.jsonl"]
```

### 入口与文件职责

| 文件或目录 | 作用 |
|---|---|
| `d-center-binary-gate.py` | 生产两阶段盲搜入口：加载任务清单或扫描 FITS、分配 section、加载模型、记录断点日志并调用核心引擎 |
| `d-center-binary-core.py` | GPU 两阶段盲搜核心：页锁定预读、显存复用、RFI 掩码、细通道消色散、CenterNet 检测、双切片 binary 分类与异步保存 |
| `d-dm-time.py` | 已知 DM / 候选复查入口：GPU 原始分辨率消色散、多倍率零拷贝 binary 分类与末尾短文件补齐 |
| `t-blind-section.py` | 命令行盲搜单 section 调试入口，支持 `--dry-run` 预览任务与输出路径 |
| `t-blind-batch.sh` | 交互节点多 GPU 盲搜批处理脚本 |
| `t-binary-bench.sh` | 固定 DM binary 分类器对比模板脚本 |
| `s-pbsspt.py` | `d-center-binary-gate.py` 与 `d-dm-time.py` 通用 PBS 提交器，按 `section_num` 均分 GPU 作业并限制单卡并发进程数 |
| `search_xzdata/run_fixed_dm_xz.sh` | `.fits.xz` 压缩观测固定 DM 控制器：按 TSV manifest 解压校验、提交 section 搜索并等待人工确认 |
| `search_xzdata/fixed_dm_runner.py` | `run_fixed_dm_xz.sh` 生成的单个 PBS section 的 Python 执行入口 |
| `c-manifest-build.py` | 预扫描数据根目录生成 `d-center-binary-gate.py` 可直接读取的任务清单 JSON |
| `c-manifest-summary.py` | 递归汇总各 beam 目录下的 `candidate_manifest.jsonl` 为 CSV 与 JSON |
| `c-data-check.py` | 拼接 8-bit FITS 绘制时频瀑布图，用于肉眼检查观测质量 |
| `extract_xz.sh` | 并发解压 `.xz` 文件并进行解压前后大小校验与原子落盘 |
| `binary_model.py` | binary 分类器模型定义，与 `binary_classification/binary_model.py` 逐字节一致 |
| `centernet_model.py` / `centernet_eval.py` | CenterNet 构建与解码定义，与 `object_detection/` 下同名文件逐字节一致 |
| `models/` | 默认权重存放目录与校验说明 |

## 环境安装

安装核心依赖后，按目标节点的 CUDA toolkit 单独安装匹配的 PyTorch、torchvision 与 CuPy（例如 `cupy-cuda12x`）。

```bash
python -m pip install -r requirements.txt
```

正式运行前确认 PyTorch 与 CuPy 均可见 GPU：

```bash
python -c "import torch, cupy; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), cupy.cuda.runtime.getDeviceCount())"
```

### 下载默认权重

默认运行需要两份公开权重，下载后放入 `models/` 目录（详见 [DRAFTS Hugging Face 仓库](https://huggingface.co/TorchLight/DRAFTS)）：

| 模型 | 文件名 | 对应配置 |
|---|---|---|
| CenterNet ConvNeXt-Tiny detector v10 | `object_best_model_centernet_conv_tiny_ema_v10.pth` | `detector_type='centernet_conv_tiny'` |
| ConvNeXt-Small binary classifier | `binary_best_model_conv_small_ema.pth` | `classifier_name='convnext_small'` |

```bash
mkdir -p models
curl -fL -o models/object_best_model_centernet_conv_tiny_ema_v10.pth https://huggingface.co/TorchLight/DRAFTS/resolve/main/object_best_model_centernet_conv_tiny_ema_v10.pth
curl -fL -o models/binary_best_model_conv_small_ema.pth https://huggingface.co/TorchLight/DRAFTS/resolve/main/binary_best_model_conv_small_ema.pth
```

支持的 detector 名称为 `centernet_conv_tiny`、`centernet_conv_small`；支持的 binary backbone 为 `convnext_tiny`、`convnext_small`。更换权重时需保持架构名称与 checkpoint 一致。

## 快速开始

### 1. 命令行单 section 盲搜

先使用 `--dry-run` 核对任务分配与输出目录，再去掉 `--dry-run` 执行搜索：

```bash
CUDA_VISIBLE_DEVICES=0 python t-blind-section.py --section 0 --gpu-num 1 --data-path /path/to/fast_observation/source/date --output-root /path/to/search_outputs/blind --beam M01 --dm-min 0 --dm-range 4096 --dm-step 1 --dm-threshold 10 --block-size 4096 --det-prob 0.45 --dry-run
```

交互式多 GPU 节点可直接运行批处理封装：

```bash
ROOT=/path/to/search_pipeline OUTPUT_ROOT=/path/to/search_outputs/blind BEAM=all GPU_NUM=8 bash t-blind-batch.sh /path/to/fast_observation/
```

### 2. 生产盲搜与任务清单

大规模目录建议先预扫描生成任务清单，避免各 section 重复遍历文件系统：

```bash
python c-manifest-build.py --data-path /path/to/CRAFTS/ --beam-filter all --output /path/to/observations/CRAFTS/task_manifest.json
```

修改 `d-center-binary-gate.py` 底部的数据路径、清单路径与 `section_num` 后，单 section 可直接执行，多卡集群通过 `s-pbsspt.py` 提交：

```bash
CUDA_VISIBLE_DEVICES=0 python d-center-binary-gate.py 0
python s-pbsspt.py -s d-center-binary-gate.py -n 1:8 -j gate -d
```

搜索完成后汇总所有 beam 的候选清单：

```bash
python c-manifest-summary.py --root /path/to/observations/CRAFTS --csv c-candidates.csv --json c-candidates.json
```

## 盲搜与输出说明

### 目录布局与任务分配

输入路径 `data_path` / `data_paths` 可指向数据根（`root/source/date/*.fits`）、source 目录（`source/date/*.fits`）或直接含 FITS 的 date 目录（`date/*.fits`）。程序自动跳过文件名含 `_N_`、`_W_`、`_F_` 的文件，并按 `-Mxx_` 聚合 beam：

- 存在多个任务时按文件数从大到小整 beam 均衡分配给各 section，整 beam 运行前会清理旧输出目录。
- 仅有一个任务且 FITS 直接位于输入目录时，按连续文件切分为 `section_num` 段，并在段首尾自动补读负 / 正 DM 色散余量（余量文件仅提供上下文，不重复搜索）；分段任务共用输出目录，不自动清理旧输出。
- 单个 FITS 读取失败时，异常会追加写入与完成日志同名前缀的 `*_bad_fits.log`，该文件按补齐段从当前窗口真实干净采样中随机替换并继续搜索后续文件。

### 关键参数配置

| 参数 | 默认值 | 说明 |
|---|---:|---|
| `dm_min` | `0` | 物理 DM 搜索起点（pc cm^-3） |
| `dm_range` | `4096` | 物理 DM 区间宽度，搜索半开区间 `[dm_min, dm_min + dm_range)` |
| `dm_step` | `1` | 相邻 DM trial 间隔；`dm_range / dm_step` 必须是 `1024` 的正整数倍 |
| `dm_threshold` | `10` | 仅保留 DM 高于该值的候选 |
| `block_size` | `4096` | 单张检测图对应的降采样后时间点数（`512` 的正整数倍） |
| `det_prob` | `0.45` | CenterNet 候选置信度阈值 |
| `class_threshold` | `0.5` | binary 对原始与 RFI 掩码两张切片的正类概率均须严格大于该值 |
| `time_factor` | `8` | 搜索时间分辨率为 `49.152 us × time_factor` |
| `rfi_filter` | `True` | 全窗快尺度与慢尺度均使用固定上限有界方差。慢尺度逐通道去掉八段中方差最大的一段，取其余七段均值。坏道在整个输入窗置零 |
| `rfi_zero_dm_filter` | `False` | 在 128、256、512 粗通道的半重叠子带内检测两端同号超阈事件，补零线性互相关确认同步后，整格全频带替换为同通道的干净采样 |
| `fits_prefetch_workers` | `2` | 页锁定主机内存预读线程数与窗口外预读深度 |

### 盲搜产物格式

盲搜输出位于 `<output-root>/<source>/CentData/<date>/<beam>/`，包含候选 review 图、DM-time 数组与逐行 JSON 清单 `candidate_manifest.jsonl`：

```text
FRB20220912A_tracking-M01_0352-TS00-FS1-BX0-DM228.0-SNR12.34.jpg
FRB20220912A_tracking-M01_0352-TS00-FS1-DC0.npy
candidate_manifest.jsonl
```

| 命名或清单字段 | 含义 |
|---|---|
| `0352` / `TS00` / `FS1` / `DC0` / `BX0` | block 起始文件号、切片号、频带（0 全带 / 1 低半带 / 2 高半带）、DM chunk 号与候选号 |
| `block_start_mjd` / `toa_sec` / `signal_mjd` | block 起始 MJD、相对秒数与绝对到达时刻（`block_start_mjd + toa_sec / 86400`） |
| `dm` / `det_score` | 检测图亚像素中心换算出的物理 DM 与 CenterNet 置信度 |
| `class_score_raw` / `class_score_masked` / `class_score` | 原始切片分数、掩码切片分数及两者最小值 |
| `snr` | 掩码切片带通归一化后全频平均轮廓的 `(峰值 - 中位数) / (1.4826 × MAD)`；无有效噪声估计时为 `null`（文件名记 `SNRNA`） |

## Fixed-DM 与压缩数据批处理

### 固定 DM 搜索（`d-dm-time.py`）

用于已知重复源回看或候选 DM 复查。修改脚本底部的 `DM`、`prob`、`section_num`、`down_sampling_rate_list`、数据路径与输出目录后运行：

```bash
CUDA_VISIBLE_DEVICES=0 python d-dm-time.py 0
python s-pbsspt.py -s d-dm-time.py -n 1:8 -j fixed-dm -w 1
```

程序对所有下采样倍率取最大公约数作为公共消色散倍率，在真实数据段上执行与盲搜核心一致的通道及可选零 DM RFI 掩码后每个输入块仅消色散一次，再分别下采样并经 DLPack 零拷贝送入 binary 分类器。输出保存至 `<save_base>/<source>/CalData/<date>/<beam>/<rate>/`。

### 压缩观测批处理（`search_xzdata/`）

`search_xzdata/run_fixed_dm_xz.sh` 负责按制表符分隔的 manifest 对 `.fits.xz` 数据执行「校验解压 -> 按 section 提交固定 DM 搜索 -> 等待人工确认 TOA」全流程，底层搜索算法直接调用 `d-dm-time.py`。

准备 manifest（列头必须严格一致）：

```text
unit_id	obs_id	beam	source_dir	prefix	expected_files	sections
example_M01	20260101	M01	/data/example/20260101	Example_tracking-M01_	280	8
```

通过 `XZ_SEARCH_*` 环境变量或本地不纳入版本控制的 preset 脚本配置运行参数：

```bash
export XZ_SEARCH_ROOT=/path/to/runs/example
export XZ_SEARCH_MANIFEST=/path/to/units_example.tsv
export XZ_SEARCH_PIPELINE_DIR=/path/to/bssearch/search_pipeline
export XZ_SEARCH_OUTPUT_BASE=/path/to/search_outputs
export XZ_SEARCH_OUTPUT_GROUP=FRB_EXAMPLE
export XZ_SEARCH_STAGING_GROUP=FRB_EXAMPLE
export XZ_SEARCH_DM=500.0
export XZ_SEARCH_PROBABILITY=0.6
export XZ_SEARCH_DOWNSAMPLE_RATES=8,16
export XZ_SEARCH_MODEL_TYPE=ConvNeXtNet
export XZ_SEARCH_MODEL_NAME=convnext_small
export XZ_SEARCH_CLASSIFIER=/path/to/classifier.pth
export XZ_SEARCH_PYTHON=/path/to/python
export XZ_SEARCH_PBS_NODE=your_node

bash search_xzdata/run_fixed_dm_xz.sh list
bash search_xzdata/run_fixed_dm_xz.sh start example_M01
bash search_xzdata/run_fixed_dm_xz.sh status example_M01
```

状态依次流转为 `PENDING -> EXTRACTING -> EXTRACTED -> SEARCH_SUBMITTED -> WAIT_TOA`（异常标记为 `SEARCH_FAILED`）。当全部 section 成功且递归检查无任何 JPG / NPY 候选时，可执行 `bash search_xzdata/run_fixed_dm_xz.sh discard-empty <unit_id>` 清理 `staging/<unit_id>` 下的临时解压 FITS（原始 `.xz` 始终保留）。如需跨节点提交或自定义集群参数，可配置 `XZ_SEARCH_PBS_SUBMIT_HOST`、`XZ_SEARCH_PBS_QUEUE`、`XZ_SEARCH_PBS_GRES`、`XZ_SEARCH_JOB_BASHRC` 与 `XZ_SEARCH_CONDA_ENV`。

### 辅助数据工具

- 批量解压 `.xz`：`./extract_xz.sh /path/to/xz_dir/ /path/to/fits/ [M01|all]` 或 `./extract_xz.sh ./files.txt /path/to/fits/`（支持 `CONCURRENT_TASKS` 环境变量）。
- 快速抽检 8-bit 瀑布图：修改 `c-data-check.py` 底部路径后运行 `python c-data-check.py 0`（`0` 对应 `M01`）。
- Fixed-DM 分类器基准对比：修改 `t-binary-bench.sh` 底部路径与对照基线后运行 `bash t-binary-bench.sh` 或 `bash t-binary-bench.sh --summarize-only`。

## PBS 提交与排错

`s-pbsspt.py` 从入口脚本主配置中读取唯一的字面量 `section_num = N,`，将全部逻辑 section 均匀分配到 `--nodes` 指定的 GPU 作业中，并通过 `--workers-per-gpu` 控制每张卡并发运行的 section 进程数。

| 参数 | 短参数 | 默认值 | 说明 |
|---|---|---:|---|
| `--script` | `-s` | 必填 | 入口脚本名（如 `d-center-binary-gate.py` 或 `d-dm-time.py`） |
| `--nodes` | `-n` | 必填 | 节点编号与 GPU 作业数，格式如 `1:8,2:8` |
| `--job-name` | `-j` | 必填 | PBS 作业名前缀 |
| `--root` | `-r` | 脚本目录 | 搜索代码运行目录 |
| `--conda-env` | `-e` | `pytorch` | PBS 作业激活的 conda 环境 |
| `--threads` | `-t` | `8` | 单个搜索进程的 CPU 线程上限 |
| `--workers-per-gpu` | `-w` | `1` | 每块 GPU 同时运行的搜索进程上限 |
| `--submit-delay` | `-p` | `2.0` | 两次 `qsub` 之间的等待秒数 |
| `--dry-run` | `-d` | 关闭 | 仅在 `pbsspt/` 下生成 PBS 脚本不提交 |
| `--status` | `-S` | 关闭 | 查询当前用户的 PBS 作业队列 |

### 共享代码同步约定

目录内及跨目录存在多处故意保留的逐字副本，修改时需保持一致：

- `binary_model.py` 与 `binary_classification/binary_model.py`、`injection_benchmark/search_runtime/binary_model.py` 逐字节一致。
- `centernet_model.py`、`centernet_eval.py` 与 `object_detection/`、`injection_benchmark/search_runtime/` 下同名文件逐字节一致。
- `d-center-binary-core.py` 与 `d-dm-time.py` 独立运行，逐字同步 `read_fits_data`、`UNPACK_KERNEL`、`load_fits_file`、`normalize_batch_gpu`、`RANDOM_U32_SOURCE` 和 `COARSE_TIME_KERNEL`。从 `BOUNDED_VAR_SUM` 到 `zero_dm_time_mask_gpu` 的掩码段还与 `dataset_generation/d-center-binary-core.py` 逐字同步。
- `load_eval_model` 和 `load_binary_classifier` 在 `d-center-binary-gate.py` 与 `d-dm-time.py` 中逐字同步。`EXCLUDED_NAME_TAGS`、`organize_file_lists` 和 `organize_file_lists_from_roots` 在 `d-center-binary-gate.py`、`d-dm-time.py` 和 `c-manifest-build.py` 中逐字同步。

### 常见排错

| 现象 | 检查项 |
|---|---|
| 提交器报错找不到 `section_num` | 确认入口脚本底部配置中恰好存在一个字面量 `section_num = N,` |
| 多进程并发时 GPU OOM | 降低 `--workers-per-gpu`、减小 `dm_range` 或 `block_size` |
| 权重加载失败或 `KeyError` | 核对 `detector_type` / `classifier_name` 与权重文件架构是否匹配 |
| 所有任务被跳过 | 检查并清理对应的 `processing_log.txt` 后重跑 |
| `NCHAN` 报错 | 当前 GPU kernel 要求 `NCHAN` 为 `512` 的正整数倍，`NBITS` 为 `2` 或 `8` |
| `import cupy` 失败 | 安装与当前 CUDA 版本匹配的 CuPy wheel（如 `cupy-cuda12x`） |

---

<p align="center">
  <sub>属于 <a href="../README.md">bssearch</a> 仓库 · 独立可部署的 FAST GPU 单脉冲搜索 runtime</sub>
</p>
