<h1 align="center">DRAFTS</h1>

<div align="center">

[中文](README.md) | English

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

<p align="center"><a href="#overview">Overview</a> · <a href="#modules">Modules</a> · <a href="#quick-start">Quick start</a> · <a href="#training-and-evaluation-data">Training and evaluation data</a> · <a href="#citation-and-license">Citation and license</a></p>

---

## Overview

DRAFTS uses CUDA-accelerated dedispersion to search for fast radio bursts (FRBs) and other single radio pulses. With an unknown dispersion measure (DM), a blind search estimates the time of arrival (TOA) and DM from time–DM maps, then checks the dynamic spectrum. With a known DM, the classifier screens time–frequency cutouts directly at multiple time scales.

```mermaid
flowchart LR
    A["FAST PSRFITS"] --> B["RFI masking and dedispersion"]
    B --> C["Blind search · CenterNet localization"]
    B --> D["Fixed DM · Multiscale cutouts"]
    C --> E["ConvNeXt classification"]
    D --> E
    E --> F["Candidates and diagnostic plots"]
```

## Modules

Each of the six modules includes its own code, dependency list, and documentation, so you can copy any module directory and run it independently.

| Module | Inputs and outputs | Common entry points |
| --- | --- | --- |
| [dataset_generation](dataset_generation/README.md) | Inject pulses into real background data and save time–DM maps in H5 files with per-frame annotations in JSON | `generate.sh` |
| [object_detection](object_detection/README.md) | Train CenterNet on annotated H5 files and save detector weights for locating candidate centers | `train.sh`, `centernet_infer.py` |
| [binary_classification](binary_classification/README.md) | Train ConvNeXt on positive and negative time–frequency examples and export classifier weights and a table of predictions | `train.sh`, `binary_infer.py` |
| [search_pipeline](search_pipeline/README.md) | Run a blind or fixed-DM search on observations and save candidate plots and arrays | `d-center-binary-gate.py`, `d-dm-time.py` |
| [injection_benchmark](injection_benchmark/README.md) | Evaluate DRAFTS and PRESTO on the same FITS files using the known parameters of injected pulses | `run_centernet.sh`, `run_presto.sh` |
| [anomaly_detection](anomaly_detection/README.md) | Train an AE or VAE on time–frequency cutouts and extract anomaly scores and latent representations | `prepare_data.py`, `train.sh` |

## Quick start

### 1. Set up the search environment

This example uses Linux, Bash, Python 3.11, an NVIDIA GPU, and CUDA Toolkit 12.6. For other CUDA versions, follow the [PyTorch](https://pytorch.org/get-started/locally/) and [CuPy](https://docs.cupy.dev/en/stable/install.html) installation guides to select compatible builds.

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

The GPU check should print `True` and the number of visible GPUs. Run the remaining commands from `search_pipeline/`.

### 2. Download pretrained weights

The [Hugging Face model repository](https://huggingface.co/TorchLight/DRAFTS) provides the ConvNeXt Small classifier and the CenterNet detector. Download both for a blind search. A fixed-DM search needs only the classifier from the first `curl` command.

```bash
mkdir -p models
base=https://huggingface.co/TorchLight/DRAFTS/resolve/main
classifier=binary_best_model_conv_small_ema.pth
detector=object_best_model_centernet_conv_tiny_ema_v10.pth
curl -fL "$base/$classifier" -o "models/$classifier"
curl -fL "$base/$detector" -o "models/$detector"
```

Verify the SHA-256 hashes against the [weight list](search_pipeline/models/PUT_WEIGHTS_HERE.txt). The [injection benchmark](injection_benchmark/README.md#安装与权重) can reuse both weights.

### 3. Run a search

Place consecutively numbered FAST PSRFITS files in one directory, for example `./observations/source/date/source_tracking-M01_0001.fits`. Both modes support 2-bit and 8-bit data with a channel count divisible by 512.

At the bottom of the chosen script, set `data_path = './observations/source/date'` and `beam_filter = 'M01'`. In `ProcessConfig`, change `section_num` from `32` to `1` to run all tasks on one GPU. The two `0` values in each command select the GPU and the section, respectively.

**[Blind search](search_pipeline/README.md#盲搜)** is for targets with an unknown DM. In `d-center-binary-gate.py`, adjust the DM range, step size, and thresholds. Give each new search its own output directory and log with `save_base = './runs/blind'` and `log_file = './blind.log'`.

```bash
CUDA_VISIBLE_DEVICES=0 python d-center-binary-gate.py 0
```

**[Fixed-DM search](search_pipeline/README.md#固定-dm)** is for targets with a known DM. In `d-dm-time.py`, set the target `DM` (pc cm⁻³) and `save_base = './runs/fixed'`. Check the classification threshold `prob` and downsampling factors `down_sampling_rate_list`.

```bash
CUDA_VISIBLE_DEVICES=0 python d-dm-time.py 0
```

Use `s-pbsspt.py` to [submit multiple sections through PBS](search_pipeline/README.md#pbs-批量提交).

### 4. Inspect candidates

- For a blind search, open `./runs/blind/source/CentData/date/M01/` to find diagnostic plots, time–DM arrays, and `candidate_manifest.jsonl`. You can [merge the per-beam manifests into a CSV file](search_pipeline/README.md#查看盲搜结果).
- Fixed-DM search groups candidate plots and dynamic spectra by downsampling factor. Results for a factor of 8 go to `./runs/fixed/source/CalData/date/M01/0008/`.

Once you confirm a candidate’s arrival time and DM, see [AFTER](https://github.com/SukiYume/AFTER) for further processing.

## Training and evaluation data

The [Hugging Face dataset](https://huggingface.co/datasets/TorchLight/DRAFTS) includes detection samples in `cent-data-*.zip`, annotations in `data_label.txt`, and classification samples in `class-data.zip`. Before training, organize the NPY files and labels into [detector H5 files](object_detection/README.md#安装与数据) or [classifier H5 files](binary_classification/README.md#安装与数据). You can also use [dataset_generation](dataset_generation/README.md) to generate detector H5 files directly.

The paper uses [FAST-FREX](https://doi.org/10.57760/sciencedb.15070) for independent model evaluation. To measure recall and count false positives with injections into your own observations, see [injection_benchmark](injection_benchmark/README.md).

## Citation and license

If you use DRAFTS in your research, please cite Zhang et al. (2025), [ApJS, 276, 20](https://doi.org/10.3847/1538-4365/ad8f31) ([arXiv:2410.03200](https://arxiv.org/abs/2410.03200)). Report your observation coverage, model weights, DM grid, filter settings, and thresholds.

Copy the BibTeX entry below into your `.bib` file and use `\cite{2025ApJS..276...20Z}` in your manuscript. AASTeX provides the `\apjs` macro. For other templates, you can spell out the journal name as `The Astrophysical Journal Supplement Series`.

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

The code is available under the [MIT License](LICENSE).

---

<p align="center"><a href="https://github.com/SukiYume/DRAFTS/issues">Report an issue</a> · <a href="https://github.com/SukiYume/DRAFTS/pulls">Pull requests</a></p>
