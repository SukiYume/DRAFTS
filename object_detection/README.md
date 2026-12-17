<h1 align="center">DRAFTS · 候选中心检测</h1>

<p align="center"><strong>用 CenterNet 在时间–DM 图上定位单脉冲，输出到达时间与 DM 对应的像素中心。</strong></p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.11-3776ab?style=flat-square">
  <img alt="Detector CenterNet" src="https://img.shields.io/badge/Detector-CenterNet-238636?style=flat-square">
  <img alt="Training PyTorch" src="https://img.shields.io/badge/Training-PyTorch-ca4828?style=flat-square">
</p>

<p align="center"><a href="#检测流程">检测流程</a> · <a href="#安装与数据">安装与数据</a> · <a href="#快速训练">快速训练</a> · <a href="#验证与权重">验证与权重</a> · <a href="#独立运行与同步">独立运行与同步</a></p>

---

## 检测流程

`centernet_data.py` 按物理场景拆分数据，将正框中心编码为热图和亚像素偏移。`centernet_model.py` 使用单通道输入，默认输出步幅为 4。`centernet_eval.py` 从热图峰值解码中心，按召回率、精确率和中心定位质量评分。

## 安装与数据

在本目录使用 Python 3.11，先安装匹配 CUDA 的 PyTorch 和 torchvision，再安装其余依赖。

```bash
python -m pip install -r requirements.txt
```

把训练 H5 放到 `Data/`，或用 `DATA_PATH` 指定目录。加载器读取该目录下的 `*.h5`，使用以下三个字段。标注 JSON 供外部查看，训练直接读取 H5。

| 字段 | 形状 | 约定 |
| --- | --- | --- |
| `images` | `(N, 512, 512)` | 时间–DM 图，`float16` 或 `float32`，读取后转为 `float32` |
| `annotations` | `(M, 5)` | 每行为 `[帧号, left, top, width, height]`。负帧占位 `[i, -1, -1, -1, -1]` 会被过滤 |
| `original_slice` | `(N,)` | 场景编号，与 H5 路径组成分组键 |

同组样本整体进入训练集或验证集。输入至少需要两个不同的组。若一个文件只有一个场景编号，其中所有帧都会进入同一个子集。训练集在切分后执行过采样。

## 快速训练

以下命令分别演示单卡和四卡训练。可选择 `centernet-resnet18`、`centernet-conv-tiny` 或 `centernet-conv-small`。搜索默认检测器对应 `centernet-conv-tiny`。

```bash
bash train.sh "0" centernet-conv-tiny
DATA_PATH=./Data LOG_DIR=./logs/multi bash train.sh "0,1,2,3" centernet-conv-tiny
```

`train.sh` 根据 GPU 列表选择进程数，启用混合精度，多卡启动前检查 NCCL 通信。第三个及后续参数传给 `centernet_train.py`。直接调用 Python 入口时，`--backbone` 默认值为 `resnet18`。

| 训练选项 | 默认值 | 说明 |
| --- | --- | --- |
| `EPOCHS`、`NUM_WORKERS` | `50`、`32` | 训练轮数和每个训练进程的数据加载进程数 |
| `BATCH_SIZE` | 每卡 `128 // 卡数`，限制在 1–32 | 按显存调整单卡批量 |
| `LOG_DIR`、`WORK_DIR` | 按模型命名的 `logs/` 子目录、`work/runtime/` | 保存训练产物和临时文件 |
| `--train-ratio`、`--seed` | `0.8`、`42` | 目标训练比例和分组随机种子 |
| `--dataset-weights` | 空字符串 | 默认按框数和目标大小过采样。启用后按文件名子串匹配，忽略大小写，首个命中生效，未命中会报错 |
| `--epoch-samples` | `0` | 自动确定采样量。指定配比时各组独立取整，实际总数可能略有差异 |
| `--close-mosaic-epochs`、`--swa-last-n` | `10`、`10` | 末段关闭 Mosaic，训练结束时对 EMA 快照求平均 |

例如，目录中有 `centernet_dataset.h5`、`centernet_dataset_crafts_2024.h5` 和 `centernet_dataset_sim.h5` 时，可分别指定 2∶3∶1 的抽样权重。

```bash
LOG_DIR=./logs/mixed bash train.sh "0" centernet-conv-tiny \
  --dataset-weights "dataset.h5=2,crafts=3,sim=1" --epoch-samples 60000
```

## 验证与权重

单卡示例将结果写入 `logs/logs_centernet_conv_tiny/`。可在有图形显示的环境中抽查验证集索引 0 到 29 的预测中心。

```bash
python centernet_infer.py --data-path ./Data --backbone convnext_tiny \
  --weights ./logs/logs_centernet_conv_tiny/best_model_ema.pth --conf 0.3 --start 0 --end 30
```

- 训练脚本每轮保存模型和指数移动平均（EMA）权重。`best_model.pth` 与 `best_model_ema.pth` 对应最佳验证轮次，`swa_model_ema.pth` 来自末段的 EMA 平均。训练参数和指标分别写入 `args.json`、`logs_centernet.json`。
- **微调**时用 `--init-weights` 读取纯模型权重，重新初始化优化器和调度器。离线从头训练可加 `--no-pretrained`。
- **恢复训练**时用 `--resume` 读取 `last_checkpoint.pth` 中的模型、EMA、优化器、调度器、混合精度状态和轮次。它与 `--init-weights` 互斥。SWA 窗口从本次进程开始累计，恢复点超过 Mosaic 关闭轮次时需核对增强状态。

## 独立运行与同步

本目录提供 `centernet_model.py` 与 `centernet_eval.py`。`search_pipeline/` 和 `injection_benchmark/search_runtime/` 各自保存逐字相同的副本。部署自训权重时，选择训练时使用的骨干网络并显式指定权重路径。

---

<p align="center"><sub>DRAFTS · 按场景切分，按候选中心验证</sub></p>
