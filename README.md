<h1 align="center">DRAFTS</h1>

<div align="center">

中文 | [English](README.en.md)

</div>

<p align="center"><strong>Deep learning-based RAdio Fast Transient Search pipeline</strong></p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.11-3776ab?style=flat-square">
  <img alt="Data PSRFITS" src="https://img.shields.io/badge/Data-PSRFITS-555555?style=flat-square">
  <a href="LICENSE"><img alt="MIT" src="https://img.shields.io/badge/License-MIT-238636?style=flat-square"></a>
  <a href="https://arxiv.org/abs/2410.03200"><img alt="arXiv:2410.03200" src="https://img.shields.io/badge/arXiv-2410.03200-b31b1b?style=flat-square"></a>
  <a href="https://huggingface.co/TorchLight/DRAFTS"><img alt="Hugging Face Models" src="https://img.shields.io/badge/Hugging%20Face-Models-ffcc4d?style=flat-square"></a>
  <a href="https://huggingface.co/datasets/TorchLight/DRAFTS"><img alt="Hugging Face Dataset" src="https://img.shields.io/badge/Hugging%20Face-Dataset-ffcc4d?style=flat-square"></a>
  <a href="https://github.com/SukiYume/AFTER"><img alt="AFTER" src="https://img.shields.io/badge/Post--search-AFTER-1f6feb?style=flat-square"></a>
</p>

<p align="center"><a href="#项目概览">项目概览</a> · <a href="#模块导航">模块导航</a> · <a href="#快速开始">快速开始</a> · <a href="#训练与评估数据">训练与评估数据</a> · <a href="#引用与许可">引用与许可</a></p>

---

## 项目概览

DRAFTS 用 CUDA 加速消色散，搜索快速射电暴（FRB）和其他射电单脉冲。色散量（DM）未知时，盲搜在时间–DM 图上估计到达时间（TOA）和 DM，再用时频图复核。已知 DM 时，分类器直接筛选多个时间尺度的时频图。

```mermaid
flowchart LR
    A["FAST PSRFITS"] --> B["RFI 掩码与消色散"]
    B --> C["盲搜 · CenterNet 定位"]
    B --> D["固定 DM · 多尺度切片"]
    C --> E["ConvNeXt 复核"]
    D --> E
    E --> F["候选与诊断图"]
```

## 模块导航

六个模块彼此独立，各自包含代码、依赖清单和说明，复制任一目录即可单独运行。

| 模块 | 输入与产物 | 常用入口 |
| --- | --- | --- |
| [dataset_generation](dataset_generation/README.md) | 在真实背景中注入脉冲，生成时间–DM 图像 H5 和逐帧标注 JSON | `generate.sh` |
| [object_detection](object_detection/README.md) | 用标注 H5 训练 CenterNet，输出候选中心检测器权重 | `train.sh`、`centernet_infer.py` |
| [binary_classification](binary_classification/README.md) | 从正负时频样本训练 ConvNeXt，输出分类权重和预测表 | `train.sh`、`binary_infer.py` |
| [search_pipeline](search_pipeline/README.md) | 对真实观测做盲搜或固定 DM 搜索，输出候选图和数组 | `d-center-binary-gate.py`、`d-dm-time.py` |
| [injection_benchmark](injection_benchmark/README.md) | 在同一批带真值的 FITS 上评估 DRAFTS 与 PRESTO | `run_centernet.sh`、`run_presto.sh` |
| [anomaly_detection](anomaly_detection/README.md) | 从时频切片训练 AE 或 VAE，输出异常分数和潜空间表示 | `prepare_data.py`、`train.sh` |

## 快速开始

### 1. 安装搜索环境

下例使用 Linux、Bash、Python 3.11、NVIDIA GPU 和 CUDA Toolkit 12.6。其他 CUDA 版本请按 [PyTorch](https://pytorch.org/get-started/locally/) 和 [CuPy](https://docs.cupy.dev/en/stable/install.html) 的安装说明选择对应构建。

```bash
git clone https://github.com/SukiYume/DRAFTS.git
cd DRAFTS/search_pipeline
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
python -m pip install cupy-cuda12x
python - <<'PY'
import torch, cupy
print(torch.cuda.is_available(), cupy.cuda.runtime.getDeviceCount())
PY
```

GPU 可用时输出 `True` 和可见卡数。后续命令均在 `search_pipeline/` 中执行。

### 2. 下载预训练权重

[Hugging Face 模型仓库](https://huggingface.co/TorchLight/DRAFTS) 提供 ConvNeXt Small 分类器和 CenterNet 检测器。盲搜下载两者，固定 DM 搜索只需第一个 `curl` 命令下载的分类器。

```bash
mkdir -p models
base=https://huggingface.co/TorchLight/DRAFTS/resolve/main
classifier=binary_best_model_conv_small_ema.pth
detector=object_best_model_centernet_conv_tiny_ema_v10.pth
curl -fL "$base/$classifier" -o "models/$classifier"
curl -fL "$base/$detector" -o "models/$detector"
```

按[权重清单](search_pipeline/models/PUT_WEIGHTS_HERE.txt)核对 SHA-256。[注入评估](injection_benchmark/README.md#安装与权重)可复用这两份权重。

### 3. 运行搜索

将连续编号的 FAST PSRFITS 放在同一目录，如 `./observations/source/date/source_tracking-M01_0001.fits`。支持 2 位和 8 位数据，通道数须为 512 的整数倍。

先编辑所选脚本底部的 `data_path = './observations/source/date'` 和 `beam_filter = 'M01'`。单卡处理全部任务时，将 `ProcessConfig` 中的 `section_num` 从 `32` 改为 `1`。命令中的两个 `0` 分别指定 GPU 和任务段号。

**[盲搜](search_pipeline/README.md#盲搜)** 适用于未知 DM 的目标。在 `d-center-binary-gate.py` 中调整 DM 范围、步长和阈值，为本次搜索指定独立的 `save_base = './runs/blind'` 和 `log_file = './blind.log'`。

```bash
CUDA_VISIBLE_DEVICES=0 python d-center-binary-gate.py 0
```

**[固定 DM 搜索](search_pipeline/README.md#固定-dm)** 适用于已知 DM 的目标。在 `d-dm-time.py` 中设置目标 `DM`（pc cm⁻³）和 `save_base = './runs/fixed'`，核对分类阈值 `prob` 和下采样倍率 `down_sampling_rate_list`。

```bash
CUDA_VISIBLE_DEVICES=0 python d-dm-time.py 0
```

多段任务可用 `s-pbsspt.py` [通过 PBS 批量提交](search_pipeline/README.md#pbs-批量提交)。

### 4. 查看候选

- 盲搜在 `./runs/blind/source/CentData/date/M01/` 下保存诊断图、时间–DM 数组和 `candidate_manifest.jsonl`，可将各波束的清单[汇总为 CSV](search_pipeline/README.md#查看盲搜结果)。
- 固定 DM 搜索按下采样倍率保存候选图和时频数组。倍率 8 的结果在 `./runs/fixed/source/CalData/date/M01/0008/`。

候选到达时间和 DM 确认后，可用 [AFTER](https://github.com/SukiYume/AFTER) 继续处理。

## 训练与评估数据

[Hugging Face 数据集](https://huggingface.co/datasets/TorchLight/DRAFTS) 提供检测样本 `cent-data-*.zip`、标注 `data_label.txt` 和分类样本 `class-data.zip`。训练前将 NPY 和标签整理成[检测 H5](object_detection/README.md#安装与数据) 或[分类 H5](binary_classification/README.md#安装与数据)。也可用 [dataset_generation](dataset_generation/README.md) 直接生成检测 H5。

论文使用 [FAST-FREX](https://doi.org/10.57760/sciencedb.15070) 独立评估模型。[injection_benchmark](injection_benchmark/README.md) 可在自有观测中注入脉冲，测量召回率和误报数。

## 引用与许可

使用 DRAFTS 开展研究时，请引用 Zhang et al. (2025), [ApJS, 276, 20](https://doi.org/10.3847/1538-4365/ad8f31)（[arXiv:2410.03200](https://arxiv.org/abs/2410.03200)），并记录观测范围、模型权重、DM 网格、过滤开关和阈值。

将以下 BibTeX 条目复制到 `.bib` 文件，在正文中使用 `\cite{2025ApJS..276...20Z}`。AASTeX 提供 `\apjs` 宏，其他模板可将期刊名写为 `The Astrophysical Journal Supplement Series`。

```bibtex
@ARTICLE{2025ApJS..276...20Z,
       author = {{Zhang}, Yong-Kun and {Li}, Di and {Feng}, Yi and {Tsai}, Chao-Wei and {Wang}, Pei and {Niu}, Chen-Hui and {Chen}, Hua-Xi and {Zhu}, Yu-Hao},
        title = "{DRAFTS: A Deep-learning-based Radio Fast Transient Search Pipeline}",
      journal = {\apjs},
     keywords = {Radio transient sources, Convolutional neural networks, Astronomy software, Astronomy databases, Astrophysics - Instrumentation and Methods for Astrophysics, Astrophysics - High Energy Astrophysical Phenomena},
         year = 2025,
        month = jan,
       volume = {276},
       number = {1},
          eid = {20},
        pages = {20},
          doi = {10.3847/1538-4365/ad8f31},
archivePrefix = {arXiv},
       eprint = {2410.03200},
 primaryClass = {astro-ph.IM},
       adsurl = {https://scixplorer.org/abs/2025ApJS..276...20Z},
      adsnote = {Provided by the SAO/NASA Astrophysics Data System}
}
```

代码采用 [MIT 许可证](LICENSE)。

---

<p align="center"><a href="https://github.com/SukiYume/DRAFTS/issues">反馈问题</a> · <a href="https://github.com/SukiYume/DRAFTS/pulls">提交改进</a></p>
