<div align="center">

# Edge-Aware Correlation and Multiscale Frequency Mixing for Solar Irradiance Super-Resolution

**경계 인지 상관 학습과 주파수 다중스케일 혼합 기반 일사량 초해상화**

[![PyTorch](https://img.shields.io/badge/PyTorch-model-EE4C2C?style=flat-square)](https://pytorch.org/)
![Scale](https://img.shields.io/badge/scale-%C3%975-334155?style=flat-square)
![Data](https://img.shields.io/badge/data-CERRA%20%7C%20NSRDB-2563EB?style=flat-square)

**[Overview](#overview) · [Results](#results) · [Quick start](#quick-start) · [Data](#data) · [Repository layout](#repository-layout)**

</div>

![Example reconstructions on CERRA and NSRDB](assets/qualitative_examples.png)

*Examples from the included test samples. Each row uses one shared color scale in W/m². CERRA source index 486 and NSRDB source index 5999 were selected for spatial variation; these examples are not the basis of the reported full-test metrics.*

## Overview

This repository contains the **FMB + ESCC** model and checkpoints used for ×5 solar irradiance super-resolution on CERRA and NSRDB. The model starts from [HiT-SIR](https://github.com/XiangZ-0/HiT-SR), replaces its spatial-channel correlation module with edge-aware correlation (ESCC), and adds a frequency mixing block (FMB) after each of the 24 transformer blocks. Reconstruction uses the shared ×5 PixelShuffle head. The architecture contains no FRR module.

```text
40 × 40 GHI  →  HiT-SIR blocks (ESCC + FMB)  →  ×5 PixelShuffle  →  200 × 200 GHI
```

The completed CERRA run was called `abl_FE`; the corresponding NSRDB run was called `Full` in the original experiment logs. These are run identifiers for the same FMB + ESCC architecture.

## Results

The values below are global pixel errors over the **complete test sets**, recomputed from the archived float16 predictions and targets in W/m². They are also stored in [`results/metrics.json`](results/metrics.json).

| Dataset | Test patches | Selected EMA iteration | RMSE ↓ | MAE ↓ |
| :-- | --: | --: | --: | --: |
| CERRA | 3,651 | 75,000 | **17.3276** | 7.2392 |
| NSRDB | 10,000 | 150,000 | **37.1337** | 16.8496 |

These are output metrics for the selected checkpoints, not per-patch validation scores. The NSRDB physical-metrics CSV from the original experiment records an RMSE of 37.1335431 W/m²; recomputation from the archived float16 arrays gives 37.1336925 W/m².

## Quick start

### Requirements

Python with PyTorch, timm, NumPy, OpenCV, and PyYAML is required. The training and evaluation code also imports the **custom `basicsr_solar` framework** from a sibling directory. That framework is part of the original Solar workspace and is **not included in this repository**. The expected layout is:

```text
workspace/
├── basicsr_solar/
└── edge-frequency-irradiance-sr/   ← this repository
```

Run these commands from the repository root after arranging that framework:

```bash
python evaluate.py cerra --sample --device cpu
python evaluate.py nsrdb --sample --device cpu
```

The sample commands use the 16 test patches committed in [`data/sample/`](data/sample/). To evaluate the complete local test sets, place their packed NumPy arrays under `data/full/` and run:

```bash
python evaluate.py cerra --device cuda
python evaluate.py nsrdb --device cuda
```

`--data-root PATH` selects another dataset root containing a `test/` split. `--save-predictions` writes new float16 predictions to `results/` without replacing the archived sample files.

To train from scratch using the complete local train and validation splits:

```bash
python train.py cerra
python train.py nsrdb
```

Both training configurations use seed 42, batch size 8, L1 loss, Adam at `1e-4`, EMA 0.999, and 150,000 iterations. Fresh training may produce different values across GPU, CUDA, and library versions.

## Data

| | CERRA | NSRDB |
| :-- | :-- | :-- |
| Local full dataset | `data/full/cerra/` | `data/full/nsrdb/` |
| Train / val / test patches | 29,067 / 3,684 / 3,651 | 100,000 / 10,000 / 10,000 |
| Train / val / test years | 2011–2018 / 2019 / 2020 | 2020–2022 / 2023 / 2024 |
| Physical scale | 951.2 W/m² | 1069.00046 W/m² |

Each split has paired `lq.npy` (`N × 1 × 40 × 40`), `gt.npy` (`N × 1 × 200 × 200`), and `time.npy` files. Values are clipped to the training p99.9 range and normalized to `[0, 1]`; low-resolution inputs were produced with OpenCV `INTER_CUBIC`.

The **Git repository includes 16 evenly spaced NumPy patches per split** and their original positions in `source_indices.npy`. Complete datasets (about 25 GB) and complete archived predictions (about 1.1 GB) are available in this local workspace under `data/full/` and `results/full/`, but are excluded from Git. The two checkpoints and the small sample predictions are included in Git.

Within the original Solar workspace, `python prepare_data.py --include-full` rebuilds the included samples and copies the complete processed arrays and archived predictions into this directory. CERRA packing is recorded in `src/data_pipeline/07_pack_processed_npy.py`; NSRDB filtering and normalization are recorded in `src/data_pipeline_nsrdb4km/05_filter_split.py` in that workspace. The original preprocessing metadata is copied into `data/full/`.

## Repository layout

```text
model/                FMB, ESCC, and the combined network
configs/              CERRA and NSRDB training/test settings
checkpoints/          selected EMA weights and SHA256 checksums
data/sample/           Git-tracked NumPy input examples
results/               full-test metrics and Git-tracked sample predictions
assets/                qualitative comparison shown above
prepare_data.py       assemble samples and local full-data copies
evaluate.py           load checkpoints and calculate RMSE / MAE
train.py              training entry point
```

The evaluator checks checkpoint SHA256 values and loads `params_ema` with strict key matching. Its output protocol converts predictions and targets to float16 W/m² before calculating global errors. Full inference should use CUDA as in the original experiment; CPU sample runs check that the architecture and checkpoints load correctly.

## Acknowledgments

The backbone is [HiT-SIR / HiT-SR](https://github.com/XiangZ-0/HiT-SR). The surrounding training framework is based on [BasicSR](https://github.com/XPixelGroup/BasicSR). Their original implementations should be cited alongside this work where appropriate.
