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

<p align="center"><a href="#项目概览">项目概览</a> · <a href="#模块导航">模块导航</a> · <a href="#快速开始">快速开始</a> · <a href="#独立运行与同步">独立运行与同步</a> · <a href="#引用与许可">引用与许可</a></p>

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

点击模块名可查看安装步骤、可运行示例、参数和输出格式。每个入口都从对应模块目录运行。

| 模块 | 输入与产物 | 常用入口 |
| --- | --- | --- |
| [dataset_generation](dataset_generation/README.md) | 在真实背景中注入脉冲，生成时间–DM 图像 H5 和逐帧标注 JSON | `generate.sh` |
| [object_detection](object_detection/README.md) | 用标注 H5 训练 CenterNet，输出候选中心检测器权重 | `train.sh`、`centernet_infer.py` |
| [binary_classification](binary_classification/README.md) | 从正负时频样本训练 ConvNeXt，输出分类权重和预测表 | `train.sh`、`binary_infer.py` |
| [search_pipeline](search_pipeline/README.md) | 对真实观测做盲搜或固定 DM 搜索，输出候选图和数组 | `t-blind-section.py`、`d-dm-time.py` |
| [injection_benchmark](injection_benchmark/README.md) | 在同一批带真值的 FITS 上评估 DRAFTS 与 PRESTO | `run_centernet.sh`、`run_presto.sh` |
| [anomaly_detection](anomaly_detection/README.md) | 从时频切片训练 AE 或 VAE，输出异常分数和潜空间表示 | `prepare_data.py`、`train.sh` |

## 快速开始

下例从仓库根目录进入搜索模块。示例环境为 Python 3.11、Bash 和 CUDA 12。先准备匹配 CUDA 的 PyTorch、torchvision 与 CuPy。各模块的 `requirements.txt` 列出本地依赖。

```bash
cd search_pipeline
python -m pip install -r requirements.txt
python -m pip install cupy-cuda12x
python t-blind-section.py --section 0 --gpu-num 1 --beam M01 \
  --data-path /path/to/observations/source/date --output-root ./runs/first --dry-run
```

将示例路径换成直接包含 FITS 的观测目录。预演会列出当前分段的文件和保存位置。正式搜索前，按[搜索说明](search_pipeline/README.md#模型权重)准备 v10 检测器和 Small 分类器，确认输出目录独立，再去掉 `--dry-run`。

- **训练检测器**时，先生成多场景 H5，再将其所在目录传给检测训练脚本的 `DATA_PATH`。
- **训练分类器**时，按类别准备带二元标签的时频 H5，训练后用独立样本检查正类概率。
- **评估模型**时，在注入基准中生成带真值的 FITS，给每套权重和参数指定独立的输出目录。

## 独立运行与同步

六个模块各自包含入口、实现、依赖清单和说明。复制任一目录并提供相应数据及权重即可独立运行。模块通过数据文件和权重衔接。相同实现以同名副本保存在使用方，维护时逐字同步。

| 来源 | 同步内容与使用方 |
| --- | --- |
| `binary_classification/` | `binary_model.py` 复制到 `search_pipeline/` 和 `injection_benchmark/search_runtime/` |
| `object_detection/` | `centernet_model.py`、`centernet_eval.py` 复制到上述两个搜索目录 |
| `dataset_generation/` | `signal_injection.py`、`generate_injections.py` 复制到 `injection_benchmark/` |
| `search_pipeline/` | `d-center-binary-core.py` 全文复制到注入基准的 `search_runtime/`。生成模块的同名文件保留所需预处理片段 |
| 搜索与生成预处理 | 两条搜索路径、生成模块及注入基准的 126 行 RFI 掩码段保持逐字一致 |

## 引用与许可

研究中使用 DRAFTS 时，请引用 [DRAFTS 论文](https://arxiv.org/abs/2410.03200)，并记录观测范围、模型权重、DM 网格、过滤开关及阈值。代码采用 [MIT 许可证](LICENSE)。

---

<p align="center"><sub>DRAFTS · 训练、搜索与受控注入评估</sub></p>
