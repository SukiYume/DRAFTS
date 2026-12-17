<h1 align="center">DRAFTS · 候选二分类</h1>

<p align="center"><strong>从消色散时频切片判断候选是否包含脉冲，并导出每个样本的正类概率。</strong></p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.11-3776ab?style=flat-square">
  <img alt="Model ConvNeXt" src="https://img.shields.io/badge/Model-ConvNeXt-238636?style=flat-square">
  <img alt="Training PyTorch" src="https://img.shields.io/badge/Training-PyTorch-ca4828?style=flat-square">
</p>

<p align="center"><a href="#分类流程">分类流程</a> · <a href="#安装与数据">安装与数据</a> · <a href="#快速训练">快速训练</a> · <a href="#推理与输出">推理与输出</a> · <a href="#独立运行与同步">独立运行与同步</a></p>

---

## 分类流程

`binary_data.py` 建立样本索引并按标签分层切分，`binary_train.py` 用训练集拟合分类器并在验证集上选择权重。`binary_infer.py` 对指定目录的全部去重样本进行推理。`visual_data.ipynb` 可用于检查预处理、正类概率与 Grad-CAM 热力图。

## 安装与数据

在本目录使用 Python 3.11 和匹配 CUDA 的 PyTorch、torchvision。训练脚本使用 Bash。

```bash
python -m pip install -r requirements.txt
```

默认读取 `Data/` 下约定文件名的 H5。程序跳过缺失文件，按文件名和 `idx` 去重。训练时应为两类各准备足够的样本，以便分层切分。

| 类别 | 文件名 | 标签 |
| --- | --- | --- |
| 脉冲 | `True_FRB.h5`、`True_LPT.h5` | `1` |
| 背景与干扰 | `False_FRB.h5`、`False_LPT.h5`、`False_FRB20240114A.h5` | `0` |

每个文件提供 `images`、`labels`、`idx` 和 `names`，可选 `sources`。`images` 存储 512 × 512 时频切片，`idx` 指向文件内的图像行。训练集在切分后重复抽样，负样本重复 2 次，符合 `binary_data.py` 中名称与来源条件的 LPT 样本重复 6 次。验证集每个样本只计一次。

## 快速训练

`train.sh` 的前两个参数为可见 GPU 编号和模型别名。单卡直接调用 Python，多卡通过 `torch.distributed.run` 启动。以下示例分别使用单卡和双卡。

```bash
bash train.sh "0" small
DATA_PATH=./Data LOG_DIR=./logs/multi bash train.sh "0,1" spp-tiny
```

| 模型别名 | 模型类型 | 训练输入 |
| --- | --- | --- |
| `tiny`、`small`、`base`、`large` | `ConvNeXtNet` | 固定 512 × 512 |
| `spp-tiny`、`spp-small` | `SPPConvNeXt` | 128 至 512 的随机多尺度输入 |

| 选项 | 默认值 | 用途 |
| --- | --- | --- |
| `DATA_PATH`、`LOG_DIR` | 本目录的 `Data/` 和按模型命名的 `logs/` 子目录 | 数据与训练输出 |
| `BATCH_SIZE`、`EPOCHS`、`NUM_WORKERS` | `32`、`50`、`16` | 每卡批量、训练轮数、每个训练进程的数据加载进程数。`BATCH_SIZE=0` 由训练入口选取批量 |
| `MASTER_PORT` | 随机选取 29500–29999 | 单机多卡通信端口 |
| `--train-ratio`、`--seed` | `0.8`、`42` | 训练比例和随机种子 |
| `--best-metric` | `f1` | 用于选择最佳验证轮次的 EMA 指标 |

脚本将第三个及后续参数传给 `binary_train.py`。默认加载 ImageNet 预训练权重，离线从头训练可追加 `--no-pretrained`。用 `--resume` 指定 `last_checkpoint.pth` 可恢复训练。

## 推理与输出

`small` 对应 `ConvNeXtNet` 和 `convnext_small`。直接调用 Python 推理时请显式指定骨干网络，默认值为 `convnext_tiny`。

```bash
python binary_infer.py --data-path ./Data \
  --weights ./logs/logs_binary_convnext_small/best_model_ema.pth \
  --model-type ConvNeXtNet --model-name convnext_small --output ./binary_predictions.csv
```

- 训练目录包含每轮模型和 EMA 权重、`best_model.pth`、`best_model_ema.pth`、`last_checkpoint.pth` 与 `logs.json`。
- CSV 将 `h5_file`、`local_idx`、`name`、`source`、`sample_key` 与 `label`、`pred`、`prob_false`、`prob_true` 对齐。终端准确率覆盖此次读取的全部样本。评估泛化能力时，请指定独立测试集目录。

## 独立运行与同步

本目录提供 `binary_model.py`，与 `search_pipeline/` 和 `injection_benchmark/search_runtime/` 的同名副本逐字同步。两个搜索入口的默认分类权重文件名均为 `binary_best_model_conv_small_ema.pth`，对应 `small` 模型。

---

<p align="center"><sub>DRAFTS · 从候选时频图到分类概率</sub></p>
