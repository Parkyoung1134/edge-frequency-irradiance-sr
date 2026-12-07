<div align="center">

# Edge-Aware Correlation and Multiscale Frequency Mixing for Solar Irradiance Super-Resolution

**경계 인지 상관 학습과 주파수 다중스케일 혼합 기반 일사량 초해상화**

[![PyTorch](https://img.shields.io/badge/PyTorch-model-EE4C2C?style=flat-square)](https://pytorch.org/)
![Scale](https://img.shields.io/badge/scale-%C3%975-334155?style=flat-square)
![Data](https://img.shields.io/badge/data-CERRA%20%7C%20NSRDB-2563EB?style=flat-square)

**[Qualitative results](#qualitative-results) · [Data](#data) · [Quantitative results](#quantitative-results) · [Quick start](#quick-start) · [Repository layout](#repository-layout)**

</div>

## Qualitative results

![Full-test qualitative comparisons on CERRA and NSRDB](assets/qualitative_comparison.png)

*CERRA and NSRDB full-test comparison figures. The CERRA figure shows the selected full-test scene and profile; NSRDB shows the selected test scene and error maps.*

## Data

| | CERRA | NSRDB |
| :-- | :-- | :-- |
| Local full dataset | `data/full/cerra/` | `data/full/nsrdb/` |
| Train / val / test patches | 29,067 / 3,684 / 3,651 | 100,000 / 10,000 / 10,000 |
| Train / val / test years | 2011–2018 / 2019 / 2020 | 2020–2022 / 2023 / 2024 |
| Physical scale | 951.2 W/m² | 1069.00046 W/m² |

Each split has paired `lq.npy` (`N × 1 × 40 × 40`), `gt.npy` (`N × 1 × 200 × 200`), and `time.npy` files. Values are clipped to the training p99.9 range and normalized to `[0, 1]`; low-resolution inputs were produced with OpenCV `INTER_CUBIC`.

The **Git repository includes 16 evenly spaced NumPy input patches per split** and their original positions in `source_indices.npy`. Complete datasets (about 25 GB) are available in this local workspace under `data/full/` and are excluded from Git. The two checkpoints are included in Git. Inference predictions are written to the ignored `predictions/` directory.

Within the original Solar workspace, `python prepare_data.py --include-full` rebuilds the included input samples and copies the complete processed arrays into this directory. CERRA packing is recorded in `src/data_pipeline/07_pack_processed_npy.py`; NSRDB filtering and normalization are recorded in `src/data_pipeline_nsrdb4km/05_filter_split.py` in that workspace. The original preprocessing metadata is copied into `data/full/`.

## Quantitative results

The tables and figures compare models on the **same test split within each dataset**. Original CSV summaries are copied under [`results/`](results/): the dataset's main table contains PSNR, SSIM, RMSE, MAE, patch mean RMSE, Edge-RMSE, Grad-MAE, and GMSD; a separate table contains HF-Error. These files are copied without changing their contents. RMSE-family and HF-Error values are in W/m²; PSNR is in dB; SSIM and GMSD are unitless. Lower errors and GMSD are better; higher PSNR and SSIM are better.

### RMSE by dataset and irradiance range

![CERRA RMSE improvement by irradiance range](assets/cerra_metric_comparison.png)

![NSRDB RMSE improvement by irradiance range](assets/nsrdb_metric_comparison.png)

Bars show RMSE improvement over bicubic interpolation for models across low, medium, and high variability groups. The CERRA and NSRDB groups use their original dataset-specific definitions.

### Patch and edge errors

![CERRA mean-patch and global RMSE comparison](assets/cerra_patch_rmse.png)

![NSRDB global and edge RMSE comparison](assets/nsrdb_edge_rmse.png)

For CERRA, the open marker is the mean of per-patch RMSE values and the filled marker is the global pixel RMSE. NSRDB plots global RMSE against Edge-RMSE, calculated over the dataset-wide top 10% of GT Sobel gradients.

### CERRA · 3,651 test patches

| Model | RMSE ↓ | PSNR ↑ | SSIM ↑ | MAE ↓ |
| :-- | --: | --: | --: | --: |
| EDSR | 18.6544 | 34.1498 | 0.9377 | 7.7845 |
| RCAN | 18.1300 | 34.3975 | 0.9415 | 7.5478 |
| SwinIR | 17.5037 | 34.7028 | 0.9450 | 7.2920 |
| HAT | 17.4055 | 34.7517 | 0.9454 | 7.2878 |
| ATD | 17.4124 | 34.7483 | 0.9457 | 7.2517 |
| DRCT | 19.7118 | 33.6709 | 0.9309 | 8.1663 |
| HiT-SIR | 17.5132 | 34.6981 | 0.9453 | 7.2917 |
| PFT | 17.5530 | 34.6784 | 0.9451 | 7.3029 |
| HiT-SIR + FMB | 17.3463 | 34.7813 | 0.9461 | 7.2429 |
| **FMB + ESCC (ours)** | **17.3276** | **34.7907** | **0.9462** | **7.2392** |

### NSRDB · 10,000 test patches

| Model | RMSE ↓ | PSNR ↑ | SSIM ↑ | MAE ↓ |
| :-- | --: | --: | --: | --: |
| EDSR | 37.2504 | 29.1569 | 0.8474 | 16.9568 |
| RCAN | 37.1558 | 29.1790 | 0.8485 | 16.8595 |
| SwinIR | 37.2694 | 29.1525 | 0.8476 | 16.9294 |
| HAT | 37.1727 | 29.1751 | 0.8482 | 16.8864 |
| ATD | 37.2105 | 29.1663 | 0.8479 | 16.8976 |
| DRCT | 37.3681 | 29.1295 | 0.8465 | 17.0706 |
| HiT-SIR | 37.1844 | 29.1723 | 0.8482 | 16.8790 |
| PFT | 37.2382 | 29.1598 | 0.8478 | 16.8979 |
| **HiT-SIR + FMB** | **37.1261** | **29.1860** | **0.8486** | **16.8442** |
| FMB + ESCC (ours) | 37.1337 | 29.1842 | 0.8485 | 16.8496 |

RMSE is computed over all test pixels; patch mean RMSE averages per-patch RMSE; PSNR uses each dataset's fixed physical range; SSIM is averaged over test patches. The CSV includes the additional Sobel and high-frequency metrics from the original Solar experiment summaries. CERRA's no-FRR `abl_FE` run and NSRDB's no-FRR `Full` run represent the same FMB + ESCC model. The CERRA checkpoint was selected at iteration 75,000 and the NSRDB checkpoint at iteration 150,000.

## Overview

This repository contains the **FMB + ESCC** model and checkpoints used for ×5 solar irradiance super-resolution on CERRA and NSRDB. The model starts from [HiT-SIR](https://github.com/XiangZ-0/HiT-SR), replaces its spatial-channel correlation module with edge-aware correlation (ESCC), and adds a frequency mixing block (FMB) after each of the 24 transformer blocks. Reconstruction uses the shared ×5 PixelShuffle head. The architecture contains no FRR module.

```text
40 × 40 GHI  →  HiT-SIR blocks (ESCC + FMB)  →  ×5 PixelShuffle  →  200 × 200 GHI
```

The completed CERRA run was called `abl_FE`; the corresponding NSRDB run was called `Full` in the original experiment logs. These are run identifiers for the same FMB + ESCC architecture.

## Quick start

### Requirements

This repository includes the [BasicSR](https://github.com/XPixelGroup/BasicSR)-based training framework and the extensions needed for the model, following the layout used by [PFT-SR](https://github.com/CVL-UESTC/PFT-SR). Use Python 3.10 or newer, install the dependencies, and run commands from the repository root:

```bash
git clone https://github.com/Parkyoung1134/edge-frequency-irradiance-sr.git
cd edge-frequency-irradiance-sr
pip install -r requirements.txt
```

### Inference

The included sample inputs can be used for a quick check:

```bash
python inference.py cerra --sample --device cpu
python inference.py nsrdb --sample --device cpu
```

These commands write predicted GHI arrays to `predictions/`. To run inference on the complete local test inputs, place their packed NumPy arrays under `data/full/` and run:

```bash
python inference.py cerra --device cuda
python inference.py nsrdb --device cuda
```

`--data-root PATH` selects another dataset root containing `test/lq.npy`. `--limit N` processes the first N patches and `--output PATH` chooses the output file. Inference does not calculate evaluation metrics; the copied source result tables are under `results/`. Prediction arrays are not included in Git.

To train from scratch using the complete local train and validation splits:

```bash
python train.py cerra
python train.py nsrdb
```

Both training configurations use seed 42, batch size 8, L1 loss, Adam at `1e-4`, EMA 0.999, and 150,000 iterations. Fresh training may produce different values across GPU, CUDA, and library versions.

## Repository layout

```text
model/                FMB, ESCC, and the combined network
basicsr/              bundled BasicSR-based framework and required extensions
configs/              CERRA and NSRDB training/test settings
checkpoints/          selected EMA weights and SHA256 checksums
data/sample/           Git-tracked NumPy input examples
results/               copied source CSV evaluation tables
predictions/           local inference outputs (excluded from Git)
assets/                qualitative and quantitative result figures
prepare_data.py       assemble samples and local full-data copies
inference.py          load checkpoints and save predicted GHI arrays
train.py              training entry point
requirements.txt      Python dependencies
```

The inference script checks checkpoint SHA256 values and loads `params_ema` with strict key matching. It saves float16 predictions in W/m². Full inference should use CUDA as in the original experiment; CPU sample runs check that the architecture and checkpoints load correctly.

## Acknowledgments

The backbone is [HiT-SIR / HiT-SR](https://github.com/XiangZ-0/HiT-SR). The bundled training framework derives from [BasicSR](https://github.com/XPixelGroup/BasicSR); its upstream license files are retained under `basicsr/`. Their original implementations should be cited alongside this work where appropriate.
