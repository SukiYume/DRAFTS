<h1 align="center">DRAFTS</h1>

<div align="center">

中文 | [English](README.en.md)

</div>

<p align="center"><strong>从射电观测中搜索单脉冲，测量候选到达时间与色散量。</strong></p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.11-3776ab?style=flat-square">
  <img alt="Data PSRFITS" src="https://img.shields.io/badge/Data-PSRFITS-555555?style=flat-square">
  <a href="LICENSE"><img alt="MIT" src="https://img.shields.io/badge/License-MIT-238636?style=flat-square"></a>
</p>

<p align="center"><a href="#项目概览">项目概览</a> · <a href="#模块导航">模块导航</a> · <a href="#快速开始">快速开始</a> · <a href="#引用与许可">引用与许可</a></p>

---

## 项目概览

DRAFTS 面向快速射电暴和其他射电暂现源。未知色散量（DM）时，盲搜在时间–DM 图上定位信号，再用消色散后的时频图复核。已知 DM 时，固定 DM 搜索直接对多个时间尺度的时频图做分类。

```mermaid
flowchart LR
    A["FAST PSRFITS"] --> B["RFI 掩码与消色散"]
    B --> C["盲搜 · CenterNet 定位"]
    B --> D["固定 DM · 多尺度切片"]
    C --> E["ConvNeXt 复核"]
    D --> E
    E --> F["候选与诊断图"]
```

训练数据生成、模型训练和注入评估围绕这两条搜索路径展开。异常检测独立使用自编码器为时频切片打分。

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

从仓库根目录进入搜索模块。下例使用 Python 3.11、Bash 和 CUDA 12。选择与 CUDA 环境匹配的 PyTorch、torchvision 和 CuPy。

```bash
cd search_pipeline
python -m pip install -r requirements.txt
python -m pip install cupy-cuda12x
```

将所需的[模型权重](search_pipeline/models/PUT_WEIGHTS_HERE.txt)放入 `models/`。选择下列一个入口，先编辑脚本底部的配置，再运行对应命令。

- 将 `data_path` 指向含 FITS 的观测目录，`save_base` 指向本次搜索的独立输出目录。
- 两个入口默认分为 32 段，命令末尾的 `0` 只运行第 0 段。单次处理全部任务时将 `section_num` 设为 `1`。

DM 未知时使用 **[盲搜](search_pipeline/README.md#盲搜)**。在 `d-center-binary-gate.py` 中设置 `ProcessConfig` 的 DM 范围、步长和阈值，核对 `beam_filter`、`detector_ckpt` 和 `classifier_ckpt`，为本次搜索指定独立的 `log_file`。

```bash
CUDA_VISIBLE_DEVICES=0 python d-center-binary-gate.py 0
```

已知 DM 时使用 **[固定 DM 搜索](search_pipeline/README.md#固定-dm)**。在 `d-dm-time.py` 中设置 `DM`、正类概率阈值 `prob` 和时间下采样倍率 `down_sampling_rate_list`，核对 `beam_filter` 和 `classifier_ckpt`。此模式只需分类器。

```bash
CUDA_VISIBLE_DEVICES=0 python d-dm-time.py 0
```

[批量提交说明](search_pipeline/README.md#pbs-批量提交)介绍如何用 `s-pbsspt.py` 通过 PBS 运行全部分段。

## 引用与许可

研究中使用 DRAFTS 时，请引用 [DRAFTS 论文](https://arxiv.org/abs/2410.03200)，并记录观测范围、模型权重、DM 网格、过滤开关及阈值。代码采用 [MIT 许可证](LICENSE)。

---

<p align="center"><sub>DRAFTS · 训练、搜索与受控注入评估</sub></p>
