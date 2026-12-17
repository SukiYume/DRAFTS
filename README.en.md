<h1 align="center">DRAFTS</h1>

<div align="center">

[中文](README.md) | English

</div>

<p align="center"><strong>Search radio observations for single pulses and measure each candidate’s arrival time and dispersion measure.</strong></p>

<p align="center">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.11-3776ab?style=flat-square">
  <img alt="Data PSRFITS" src="https://img.shields.io/badge/Data-PSRFITS-555555?style=flat-square">
  <a href="LICENSE"><img alt="MIT" src="https://img.shields.io/badge/License-MIT-238636?style=flat-square"></a>
</p>

<p align="center"><a href="#overview">Overview</a> · <a href="#modules">Modules</a> · <a href="#quick-start">Quick start</a> · <a href="#citation-and-license">Citation and license</a></p>

---

## Overview

DRAFTS searches for fast radio bursts and other radio transients. When the dispersion measure (DM) is unknown, a blind search locates signals in time–DM maps and checks each candidate in a dedispersed dynamic spectrum. When the DM is known, a fixed-DM search classifies time–frequency cutouts directly at multiple time scales.

```mermaid
flowchart LR
    A["FAST PSRFITS"] --> B["RFI masking and dedispersion"]
    B --> C["Blind search · CenterNet localization"]
    B --> D["Fixed DM · Multiscale cutouts"]
    C --> E["ConvNeXt classification"]
    D --> E
    E --> F["Candidates and diagnostic plots"]
```

Training data generation, model training, and injection benchmarks support both search modes. A separate anomaly detection module uses autoencoders to score time–frequency cutouts.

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

Start at the repository root and enter the search module. This example uses Python 3.11, Bash, and CUDA 12. Choose builds of PyTorch, torchvision, and CuPy that match your CUDA installation.

```bash
cd search_pipeline
python -m pip install -r requirements.txt
python -m pip install cupy-cuda12x
```

Place the required [model weights](search_pipeline/models/PUT_WEIGHTS_HERE.txt) in `models/`. Choose one of the two scripts below and edit the settings at the bottom before running the corresponding command.

- Set `data_path` to the observation directory containing the FITS files and `save_base` to a dedicated output directory for this run.
- Both scripts divide the work into 32 sections by default. The trailing `0` runs only section 0. Set `section_num` to `1` to process all tasks in one run.

Use a **[blind search](search_pipeline/README.md#盲搜)** when the DM is unknown. In `d-center-binary-gate.py`, set the DM range, step size, and thresholds in `ProcessConfig`. Check `beam_filter`, `detector_ckpt`, and `classifier_ckpt`, and choose a separate `log_file` for this run.

```bash
CUDA_VISIBLE_DEVICES=0 python d-center-binary-gate.py 0
```

Use a **[fixed-DM search](search_pipeline/README.md#固定-dm)** when the DM is known. In `d-dm-time.py`, set the target `DM`, the positive-class probability threshold `prob`, and the time downsampling factors `down_sampling_rate_list`. Check `beam_filter` and `classifier_ckpt`. This mode requires only the classifier.

```bash
CUDA_VISIBLE_DEVICES=0 python d-dm-time.py 0
```

The [batch submission guide](search_pipeline/README.md#pbs-批量提交) explains how to run all sections with `s-pbsspt.py` and PBS.

## Citation and license

If you use DRAFTS in your research, cite the [DRAFTS paper](https://arxiv.org/abs/2410.03200) and report your observation coverage, model weights, DM grid, filter settings, and thresholds. The code is available under the [MIT License](LICENSE).

---

<p align="center"><sub>DRAFTS · Training, search, and controlled injection benchmarks</sub></p>
