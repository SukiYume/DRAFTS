<h1 align="center">DRAFTS · 候选中心检测</h1>

<p align="center"><strong>用 CenterNet 在时间–DM 图上定位单脉冲，输出到达时间与 DM 对应的像素中心。</strong><br>本目录可独立运行。</p>

<p align="center">
  <img alt="Python 3.10+" src="https://img.shields.io/badge/Python-3.10%2B-3776ab?style=flat-square">
  <img alt="Detector CenterNet" src="https://img.shields.io/badge/Detector-CenterNet-238636?style=flat-square">
  <img alt="Training PyTorch" src="https://img.shields.io/badge/Training-PyTorch-ca4828?style=flat-square">
</p>

<p align="center"><a href="#检测流程">检测流程</a> · <a href="#安装与数据">安装与数据</a> · <a href="#快速训练">快速训练</a> · <a href="#验证与权重">验证与权重</a></p>

---

## 检测流程

CenterNet 从单通道时间–DM 图预测中心热图和亚像素偏移。验证时按召回率、精确率和中心定位质量选择权重。

## 安装与数据

在本目录使用 Python 3.10+，先安装匹配 CUDA 的 PyTorch 和 torchvision，再安装其余依赖。

```bash
python -m pip install -r requirements.txt
```

[Hugging Face 检测数据](https://huggingface.co/datasets/TorchLight/DRAFTS/tree/main) 包含 `cent-data-*.zip` 和 `data_label.txt`。按 `save_name` 和 `freq_slice` 匹配 NPY 与标注。切分或缩放到 512 × 512 时，按相同变换换算标注框坐标。同一场景的图像写入同一 H5，使用相同的 `original_slice`。

把训练 H5 放到 `Data/`，或用 `DATA_PATH` 指定目录。训练直接读取目录内 `*.h5` 的三个字段。

| 字段 | 形状 | 约定 |
| --- | --- | --- |
| `images` | `(N, 512, 512)` | 时间–DM 图，`float16` 或 `float32`，读取后转为 `float32` |
| `annotations` | `(M, 5)` | 每行为 `[帧号, left, top, width, height]`。负帧占位 `[i, -1, -1, -1, -1]` 会被过滤 |
| `original_slice` | `(N,)` | 场景编号，与 H5 路径组成分组键 |

至少准备两个场景组。同组图像一起划入训练集或验证集，只有训练集参与过采样。

## 快速训练

以下命令分别演示单卡和四卡训练。可选择 `centernet-resnet18`、`centernet-conv-tiny` 或 `centernet-conv-small`。搜索默认检测器对应 `centernet-conv-tiny`。

```bash
bash train.sh "0" centernet-conv-tiny
DATA_PATH=./Data LOG_DIR=./logs/multi bash train.sh "0,1,2,3" centernet-conv-tiny
```

`train.sh` 每张卡启动一个训练进程并启用混合精度。第三个及后续参数传给 `centernet_train.py`。

| 训练选项 | 默认值 | 说明 |
| --- | --- | --- |
| `EPOCHS`、`NUM_WORKERS` | `50`、`32` | 训练轮数和每个训练进程的数据加载进程数 |
| `BATCH_SIZE` | 每卡 `128 // 卡数`，限制在 1–32 | 按显存调整单卡批量 |
| `LOG_DIR`、`WORK_DIR` | 按模型命名的 `logs/` 子目录、`work/runtime/` | 保存训练产物和临时文件 |
| `--train-ratio`、`--seed` | `0.8`、`42` | 目标训练比例和分组随机种子 |
| `--dataset-weights` | 空字符串 | 按文件名子串指定抽样配比，启用时需覆盖所有输入文件 |
| `--epoch-samples` | `0` | 每轮目标样本数，`0` 表示自动确定 |
| `--close-mosaic-epochs`、`--swa-last-n` | `10`、`10` | 末段关闭 Mosaic，训练结束时对 EMA 快照求平均 |

例如，目录中有 `centernet_dataset.h5`、`centernet_dataset_crafts_2024.h5` 和 `centernet_dataset_sim.h5` 时，可分别指定 2∶3∶1 的抽样权重。

```bash
LOG_DIR=./logs/mixed bash train.sh "0" centernet-conv-tiny \
  --dataset-weights "dataset.h5=2,crafts=3,sim=1" --epoch-samples 60000
```

## 验证与权重

使用 Hugging Face 上的 [CenterNet 检测器](https://huggingface.co/TorchLight/DRAFTS/resolve/main/object_best_model_centernet_conv_tiny_ema_v10.pth) 时，将下例的 `--weights` 指向下载的文件，保留 `--backbone convnext_tiny`。

单卡示例将结果写入 `logs/logs_centernet_conv_tiny/`。在图形环境中用相同的骨干网络和数据划分抽查验证集前 30 张图，绿色标记真值中心，红色标记预测中心。

```bash
python centernet_infer.py --data-path ./Data --backbone convnext_tiny \
  --weights ./logs/logs_centernet_conv_tiny/best_model_ema.pth --conf 0.3 --start 0 --end 30
```

- `best_model.pth` 和 `best_model_ema.pth` 分别保存最佳验证轮次的模型和指数移动平均（EMA）权重。`swa_model_ema.pth` 保存末段 EMA 权重的平均值。训练参数和指标分别见 `args.json` 和 `logs_centernet.json`。
- 微调时用 `--init-weights` 指定模型权重，续训时用 `--resume` 指定 `last_checkpoint.pth`。离线从头训练可加 `--no-pretrained`。

**部署到搜索目录**

- 将选定的 `best_model_ema.pth` 复制到 `search_pipeline/models/`，以 `detector.pth` 保存。
- 在 `d-center-binary-gate.py` 底部设置 `detector_ckpt = './models/detector.pth'`，核对 `detector_type`。骨干 `convnext_tiny` 对应 `centernet_conv_tiny`，`convnext_small` 对应 `centernet_conv_small`。

---

<p align="center"><sub>DRAFTS · 按场景切分，按候选中心验证</sub></p>
