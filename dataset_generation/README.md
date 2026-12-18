<h1 align="center">DRAFTS · 训练数据生成</h1>

<p align="center"><strong>把模拟脉冲注入真实 FAST 背景，生成带中心标注的时间–DM 图。</strong><br>本目录可独立运行。</p>

<p align="center">
  <img alt="Python 3.10+" src="https://img.shields.io/badge/Python-3.10%2B-3776ab?style=flat-square">
  <img alt="GPU CuPy" src="https://img.shields.io/badge/GPU-CuPy-238636?style=flat-square">
  <img alt="Output HDF5" src="https://img.shields.io/badge/Output-HDF5-555555?style=flat-square">
</p>

<p align="center"><a href="#生成流程">生成流程</a> · <a href="#安装与输入">安装与输入</a> · <a href="#快速开始">快速开始</a> · <a href="#参数与恢复">参数与恢复</a> · <a href="#输出格式">输出格式</a></p>

---

## 生成流程

每个注入场景生成多个时间尺度和 DM 窗口的训练图。每张图用 1024 个 DM 试探值，相邻两行合为一个 DM 像素。注入图与背景图共用掩码，按净响应标注脉冲。

```mermaid
flowchart LR
    A["连续 M01 背景"] --> B["注入与量化"]
    B --> C["RFI 掩码与消色散"]
    C --> D["多尺度图像与标注"]
    D --> E["分片合并 · H5 和 JSON"]
```

模拟脉冲沿冷等离子体色散曲线延迟，采用高斯频谱包络，可叠加子脉冲、闪烁和散射尾。信号强度和量化方式见[注入信号模型](../injection_benchmark/README.md#注入信号模型)。

| 文件 | 用途 |
| --- | --- |
| [`generate.sh`](generate.sh) | 调度各 GPU 生成分片，全部成功后启动合并 |
| [`multiscale_dataset.py`](multiscale_dataset.py) | 扫描背景、抽取场景参数，生成多尺度图像和标注分片 |
| [`signal_injection.py`](signal_injection.py) | 构造脉冲时频模板，标定幅度并量化 |
| [`d-center-binary-core.py`](d-center-binary-core.py) | 在 GPU 上计算 RFI 掩码并消色散 |
| [`finalize_multiscale.py`](finalize_multiscale.py) | 合并分片，导出 H5 和逐帧标注 JSON |
| [`preview_multiscale.py`](preview_multiscale.py) | 预览 H5 图像和标注中心 |
| [`generate_injections.py`](generate_injections.py) | 单独生成完整的 8 位和 2 位注入 FITS 及真值清单 `truth_manifest.jsonl` |

## 安装与输入

在本目录运行命令。使用 Python 3.10+ 和 NVIDIA GPU，按 CUDA 版本选择 CuPy。下例使用 CUDA 12。

```bash
python -m pip install -r requirements.txt
python -m pip install cupy-cuda12x
```

`BACKGROUND_ROOTS` 指向一个或多个背景目录，以空格分隔。程序递归查找 `*-M01_????.fits`，按观测和文件名前缀分组。每组编号须连续，使用频率升序的 8 位 AA/BB 数据，通道数为 512 的整数倍，采样间隔须整除 49.152 µs 和 393.216 µs。

每组默认至少需要 28 个连续文件，首尾各跳过 10 个，中间至少保留 8 个。

## 快速开始

先生成 8 张图并在 `trial/previews/` 中查看标注。示例保留分片，便于检查合并前的数据。

```bash
export BACKGROUND_ROOTS=/path/to/background_fits
COUNT=8 DATASET_NAME=trial DELETE_SHARDS=0 bash generate.sh "0" ./trial
python preview_multiscale.py --input ./trial/centernet_dataset_trial.h5 --count 8
```

完整训练集可用多张卡并行生成。第一个位置参数是 GPU 列表，第二个是输出目录，其余参数传入 `multiscale_dataset.py --prepare`。

```bash
DATASET_NAME=sim bash generate.sh "0,1" ./training_data
```

`generate.sh` 按 GPU 轮流分配分片，全部成功后由 `finalize_multiscale.py` 合并图像和标注。

## 参数与恢复

训练图的全部 FRB 物理与采样参数集中在 [`multiscale_dataset.py`](multiscale_dataset.py) 顶部的常量和 `sampling_options()` 中。单次生成可在输出目录后追加选项，例如 `--dm-range 100 2000 --width-ms 1 20`。

| 参数 | 默认值 | 用途 |
| --- | --- | --- |
| `GPUS`、`OUTPUT_DIR` | `0`、本目录下的 `output/` | 前两个位置参数优先 |
| `DATASET_NAME`、`COUNT` | `sim`、`240000` | 文件名后缀和最终图像数 |
| `SHARD_SIZE`、`SEED` | `1000`、`20261216` | 每个分片的图像数和随机种子 |
| `DELETE_SHARDS` | `1` | 成功导出后移除分片和清单，设为 `0` 可保留 |
| `--segment-files`、`--scenes-per-segment` | `16`、`125` | 每段最多读取的文件数和复用场景数 |
| `--views-per-signal`、`--positive-snr` | `8`、`4.0` | 每个信号的视图数和正框信噪比下限 |
| `--dm-range`、`--width-ms` | `5 4000`、`0.2 500` | 注入 DM 范围（pc cm⁻³）和脉宽范围（ms） |
| `--packed2-fraction`、`--zero-dm-fraction` | `0.25`、`0.40` | 采用 2 位量化、启用零 DM 时间掩码的场景比例 |

新任务使用空输出目录。中断后若 `shards/manifest.json` 完整，可用下列命令在单卡上补齐缺失分片并合并。合并前确认目标 H5 和 JSON 文件尚未生成。

```bash
CUDA_VISIBLE_DEVICES=0 python multiscale_dataset.py --output ./training_data --slot 0 --slots 1
python finalize_multiscale.py --output ./training_data --dataset-name sim --delete-shards
```

## 输出格式

`centernet_dataset_sim.h5` 只含下列五个数据集。`N` 是图像数，`M` 是全部标注行数，包含负帧占位行。

| 数据集 | 形状与类型 | 含义 |
| --- | --- | --- |
| `images` | `(N, 512, 512)`，`float16` | 按 1% 和 99.5% 分位归一化，gzip 压缩级别 1 |
| `annotations` | `(M, 5)`，`float32` | `[帧号, left, top, width, height]`，负帧为 `[帧号, -1, -1, -1, -1]` |
| `original_slice` | `(N,)`，`int32` | 同一场景各视图共享的编号 |
| `original_filename` | `(N,)`，UTF-8 | 背景 FITS 文件名 |
| `original_path` | `(N,)`，UTF-8 | 背景 FITS 路径 |

`centernet_dataset_sim_annotations.json` 以从零开始的帧号字符串为键，值为该帧的框列表。坐标单位为图像像素。

```json
{"0": [[152.0, 85.0, 32.0, 24.0]], "1": [[-1.0, -1.0, -1.0, -1.0]]}
```

---

<p align="center"><sub>DRAFTS · 同一场景的多尺度视图共享分组编号</sub></p>
