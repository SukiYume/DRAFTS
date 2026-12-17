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

<p align="center"><a href="#overview">Overview</a> · <a href="#modules">Modules</a> · <a href="#quick-start">Quick start</a> · <a href="#standalone-use-and-synchronization">Standalone use and synchronization</a> · <a href="#citation-and-license">Citation and license</a></p>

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

Follow each module link for installation instructions, runnable examples, parameters, and output formats (in Chinese). Run each entry point from its module directory.

| Module | Inputs and outputs | Common entry points |
| --- | --- | --- |
| [dataset_generation](dataset_generation/README.md) | Inject pulses into real background data and save time–DM maps in H5 files with per-frame annotations in JSON | `generate.sh` |
| [object_detection](object_detection/README.md) | Train CenterNet on annotated H5 files and save detector weights for locating candidate centers | `train.sh`, `centernet_infer.py` |
| [binary_classification](binary_classification/README.md) | Train ConvNeXt on positive and negative time–frequency examples and export classifier weights and a table of predictions | `train.sh`, `binary_infer.py` |
| [search_pipeline](search_pipeline/README.md) | Run a blind or fixed-DM search on observations and save candidate plots and arrays | `t-blind-section.py`, `d-dm-time.py` |
| [injection_benchmark](injection_benchmark/README.md) | Evaluate DRAFTS and PRESTO on the same FITS files using the known parameters of injected pulses | `run_centernet.sh`, `run_presto.sh` |
| [anomaly_detection](anomaly_detection/README.md) | Train an AE or VAE on time–frequency cutouts and extract anomaly scores and latent representations | `prepare_data.py`, `train.sh` |

## Quick start

Start at the repository root. This example uses Python 3.11, Bash, and CUDA 12. Choose builds of PyTorch, torchvision, and CuPy that match your CUDA installation. Each module lists its dependencies in `requirements.txt`.

```bash
cd search_pipeline
python -m pip install -r requirements.txt
python -m pip install cupy-cuda12x
python t-blind-section.py --section 0 --gpu-num 1 --beam M01 \
  --data-path /path/to/observations/source/date --output-root ./runs/first --dry-run
```

Replace the example path with the observation directory that directly contains the FITS files. The dry run lists the files assigned to this section and their output locations. Before running the search, follow the [model weights guide](search_pipeline/README.md#模型权重) to prepare the v10 detector and Small classifier, choose a dedicated output directory, and remove `--dry-run`.

- **To train a detector**, generate H5 files covering multiple scenes and set `DATA_PATH` in the training environment to the directory containing those files.
- **To train a classifier**, organize time–frequency H5 files by class with binary labels. After training, check the positive-class probabilities on independent samples.
- **To evaluate models**, use the injection benchmark to generate FITS files with known ground truth. Give each combination of weights and search parameters its own output directory.

## Standalone use and synchronization

Each of the six modules includes its own entry points, implementation, dependency list, and documentation. Copy a module directory and supply the required data and weights to run it independently. Modules exchange data files and model weights. Where modules use the same code, each keeps a copy under the same filename. Keep the copies byte-for-byte identical when editing them.

| Source | Files and destinations |
| --- | --- |
| `binary_classification/` | Copy `binary_model.py` to `search_pipeline/` and `injection_benchmark/search_runtime/` |
| `object_detection/` | Copy `centernet_model.py` and `centernet_eval.py` to both search directories above |
| `dataset_generation/` | Copy `signal_injection.py` and `generate_injections.py` to `injection_benchmark/` |
| `search_pipeline/` | Copy the full `d-center-binary-core.py` to the benchmark’s `search_runtime/` directory. The file of the same name in the data generation module contains the preprocessing sections it needs |
| Search and data preprocessing | Keep the 126-line RFI masking block byte-for-byte identical across both search modes, the data generation module, and the injection benchmark |

## Citation and license

If you use DRAFTS in your research, cite the [DRAFTS paper](https://arxiv.org/abs/2410.03200) and report your observation coverage, model weights, DM grid, filter settings, and thresholds. The code is available under the [MIT License](LICENSE).

---

<p align="center"><sub>DRAFTS · Training, search, and controlled injection benchmarks</sub></p>
