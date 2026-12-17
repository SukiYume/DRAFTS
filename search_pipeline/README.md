<h1 align="center">DRAFTS · 单脉冲搜索</h1>

<p align="center"><strong>在 FAST 观测中进行 GPU 盲搜或固定 DM 搜索。</strong></p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.11-3776ab?style=flat-square">
  <img alt="GPU CUDA" src="https://img.shields.io/badge/GPU-CUDA-238636?style=flat-square">
  <img alt="Input PSRFITS" src="https://img.shields.io/badge/Input-PSRFITS-555555?style=flat-square">
</p>

<p align="center"><a href="#搜索路径">搜索路径</a> · <a href="#安装与输入">安装与输入</a> · <a href="#模型权重">模型权重</a> · <a href="#盲搜">盲搜</a> · <a href="#固定-dm">固定 DM</a> · <a href="#pbs-与压缩观测">PBS 与压缩观测</a> · <a href="#独立运行与同步">独立运行与同步</a></p>

---

## 搜索路径

| 任务 | 入口 | 结果 |
| --- | --- | --- |
| 未知 DM | `t-blind-section.py` 或 `d-center-binary-gate.py` | CenterNet 定位时间–DM 中心，ConvNeXt 复核时频切片 |
| 已知 DM | `d-dm-time.py` 或 `search_xzdata/fixed_dm_runner.py` | 按指定 DM 消色散，在一个或多个时间倍率上分类 |
| 大批观测 | `c-manifest-build.py`、`s-pbsspt.py` | 生成观测清单，按分段组织 PBS 作业 |

```mermaid
flowchart LR
    A["PSRFITS 预读"] --> B["GPU 解包与 RFI 掩码"]
    B --> C["盲搜 · 时间–DM 图"]
    C --> D["CenterNet 检测"]
    D --> E["原始及掩码切片复核"]
    B --> F["固定 DM · 多倍率时频图"]
    F --> G["ConvNeXt 分类"]
```

## 安装与输入

在本目录使用 Python 3.11 和 NVIDIA GPU。安装匹配 CUDA 的 PyTorch、torchvision 和 CuPy。下例使用 CUDA 12。

```bash
python -m pip install -r requirements.txt
python -m pip install cupy-cuda12x
python -c "import torch, cupy; print(torch.cuda.is_available(), cupy.cuda.runtime.getDeviceCount())"
```

输入按 `源名/观测日期/` 组织，文件名含 `-M01_` 等波束标识。使用连续编号的 `source_tracking-M01_0001.fits` 一类文件。固定 DM 入口从末尾四位编号换算时间。扫描器跳过含 `_N_`、`_W_` 或 `_F_` 的文件。支持 2 位及 8 位 PSRFITS，通道数须为 512 的整数倍。

## 模型权重

将所需文件放入 `models/`。默认模型的 `DRAFTS_MODEL_BASE_URL` 下载约定与 SHA-256 见 [PUT_WEIGHTS_HERE.txt](models/PUT_WEIGHTS_HERE.txt)。固定 DM 搜索只需分类器。

| 用途 | 文件名 | 配置 |
| --- | --- | --- |
| 默认检测器 | `object_best_model_centernet_conv_tiny_ema_v10.pth` | `centernet_conv_tiny` |
| 默认分类器 | `binary_best_model_conv_small_ema.pth` | `convnext_small` |
| 可选 v20 最佳 EMA | `object_best_model_centernet_conv_tiny_ema_v20.pth` | `centernet_conv_tiny` |
| 可选 v20 SWA | `object_best_model_centernet_conv_tiny_ema_v20_swa.pth` | `centernet_conv_tiny` |

选择 v20 时，在单段命令中传入 `--detector-ckpt models/object_best_model_centernet_conv_tiny_ema_v20.pth`，或在批处理脚本中设置 `DETECTOR_CKPT`。SWA 使用表中相应文件名。每套权重使用独立输出目录。

## 盲搜

将 `OBS` 设为直接包含 FITS 的观测目录。先预演文件分配，确认 `section_file_lists` 有任务，再移除 `--dry-run` 运行。包装脚本加载 `d-center-binary-gate.py`，由后者调用 `d-center-binary-core.py`。

```bash
OBS=/path/to/observations/source/date
CUDA_VISIBLE_DEVICES=0 python t-blind-section.py --section 0 --gpu-num 1 \
  --data-path "$OBS" --output-root ./runs/blind_v10 --beam M01 --dry-run
```

批处理脚本接收一个或多个观测路径。`GPU_NUM` 默认 8，进程依次使用从 0 开始的 GPU 编号。每个输入路径都会启动一组进程。

```bash
GPU_NUM=2 BEAM=M01 OUTPUT_ROOT=./runs/two_cards bash t-blind-batch.sh "$OBS"
```

| 单段参数 | 批处理变量 | 默认值与含义 |
| --- | --- | --- |
| `--dm-min`、`--dm-range`、`--dm-step` | `DM_MIN`、`DM_RANGE`、`DM_STEP` | `0`、`4096`、`1`。搜索区间为左闭右开，单位为 pc cm⁻³。宽度除以步长须为 1,024 的正整数倍 |
| `--dm-threshold`、`--det-prob` | `DM_THRESHOLD`、`DET_PROB` | 保留 DM 大于 10 的候选，检测置信度阈值为 0.45 |
| `--time-factor`、`--block-size` | `TIME_FACTOR`、`BLOCK_SIZE` | `8`、`4096`。搜索采样间隔为 49.152 µs 乘以时间倍率，块长为 512 的整数倍 |

盲搜的原始与掩码时频切片正类概率都须大于 0.5。盲搜和固定 DM 搜索均默认启用通道过滤，`rfi_filter = True`，零 DM 时间掩码默认为 `rfi_zero_dm_filter = False`。

> [!WARNING]
> 每次重跑请使用独立输出根目录。整波束盲搜会先清空该波束的目标目录，分段盲搜会追加候选清单。直接运行 gate 时还需为当前搜索指定匹配的 `log_file`，完成日志中已有的任务标识会被跳过。

结果写入 `输出根/源名/CentData/日期/波束/`。`candidate_manifest.jsonl` 每行记录候选的时间、DM、模型分数及文件路径。JPG 展示诊断图，NPY 保存时间–DM 数据。下面的命令递归汇总已完成的搜索。

```bash
python c-manifest-summary.py --root ./runs/blind_v10 --csv ./c-candidates.csv
```

## 固定 DM

下面的单段入口接受一个观测和一个波束。示例使用 DM 500 pc cm⁻³、时间下采样倍率 8 和 16。倍率以原始采样间隔为单位。

```bash
CUDA_VISIBLE_DEVICES=0 python search_xzdata/fixed_dm_runner.py \
  --section 0 --section-num 1 --data-path /path/to/observations/source/date \
  --output-root ./runs/fixed --beam M01 --dm 500 --probability 0.6 \
  --downsample-rates 8,16 --search-script ./d-dm-time.py \
  --classifier ./models/binary_best_model_conv_small_ema.pth \
  --model-type ConvNeXtNet --model-name convnext_small
```

该命令将通过阈值的时频图和数组保存到 `runs/fixed/CalData/日期/波束/0008/`、`0016/`。直接使用 `d-dm-time.py` 时，先在主程序配置观测路径、`save_base` 和目标 DM，再用 `python d-dm-time.py 0` 运行第 0 段。模板配置为 `DM=1376.5`、`prob=0.6`、`down_sampling_rate_list=(8,)`、`section_num=32`。同一目录重跑可能混合不同批次的结果。

如需检查输入，可先设置 `c-data-check.py` 中的 `data_path`，运行 `python c-data-check.py 0` 按每五个文件一组绘制 M01 诊断图。`t-binary-bench.sh` 用于比较 Tiny 与 Small 分类器。运行前需配置观测路径、GPU 编号和两份权重。脚本默认 `CLEAN_OUTPUT=1`，会清理对应的任务输出目录，可用 `--summarize-only` 汇总已有结果。

## PBS 与压缩观测

先配置目标入口底部的数据路径、波束、保存根和模型。gate 的 `data_path` 优先，其次读取已存在的 `task_manifest`，其余情况扫描 `data_paths`。清单记录生成时选择的波束。下例生成清单并预览 PBS 脚本。

```bash
python c-manifest-build.py --data-path /path/to/observations --beam-filter all --output ./tasks.json
python s-pbsspt.py --script d-center-binary-gate.py --nodes 1:2 --job-name blind --dry-run
```

将 gate 的 `data_path` 设为 `None` 并将 `task_manifest` 指向 `tasks.json` 即可使用清单。提交器从入口中读取唯一的 `section_num` 字面量。`1:2` 表示在编号 1 的节点上安排两个单 GPU 作业，按实际资源和环境调整 `--nodes` 与 `--conda-env`。`--dry-run` 生成 `pbsspt/` 文件，正式提交需去掉该选项。

只有单个波束任务且 FITS 直接位于输入路径时，分段才按连续文件范围切分并补读色散余量。其他情况按整波束分配。检查日志中的实际文件数和成功分段，空分段会正常退出。

`search_xzdata/run_fixed_dm_xz.sh` 按 TSV 清单处理 `.fits.xz`。首行按下列顺序使用制表符分隔。

```text
unit_id	obs_id	beam	source_dir	prefix	expected_files	sections
```

- `list` 读取 `XZ_SEARCH_ROOT` 和 `XZ_SEARCH_MANIFEST`。每行指定观测、波束、压缩文件目录、前缀、预期数量和分段数。
- `start <unit_id>` 使用 `XZ_SEARCH_OUTPUT_BASE`、`XZ_SEARCH_OUTPUT_GROUP`、`XZ_SEARCH_DM`、`XZ_SEARCH_PROBABILITY`、`XZ_SEARCH_DOWNSAMPLE_RATES`、`XZ_SEARCH_MODEL_TYPE`、`XZ_SEARCH_MODEL_NAME`、`XZ_SEARCH_CLASSIFIER` 与 `XZ_SEARCH_PBS_NODE`。默认由 `extract_xz.sh` 解压，调用 `d-dm-time.py` 搜索。
- `status <unit_id>` 查看任务进度。全部分段成功后进入 `WAIT_TOA`，保留解压数据供核对。`discard-empty` 仅用于已确认没有 JPG 或 NPY 候选的完整任务。

## 独立运行与同步

`binary_model.py` 来自 `binary_classification/`，`centernet_model.py` 和 `centernet_eval.py` 来自 `object_detection/`。盲搜核与注入基准的搜索核全文同步。固定 DM 入口独立包含 FITS 读取与 RFI 处理，126 行掩码段同时与生成模块保持逐字一致。

---

<p align="center"><sub>DRAFTS · 文件分段、GPU 搜索与候选汇总</sub></p>
