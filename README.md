# ViT vs CNN: Spectral and Corruption Robustness on Remote Sensing Imagery

![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-timm-ee4c2c)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

How do a CNN (ResNet34) and a Vision Transformer (ViT-S/16) hold up on satellite imagery when spectral bands go missing or the sensor is noisy? This repository trains both models on EuroSAT (RGB and 13-band Sentinel-2), stress-tests them under controlled corruptions, checks transfer to UC Merced, and compares them with paired statistics across seeds.

![Experiment pipeline](docs/pipeline.svg)

## Key results

13-band EuroSAT, ImageNet-initialised models, fixed stratified 70/15/15 split, 3 training seeds. Accuracy is the mean over seeds; *p* is a paired t-test, Benjamini-Hochberg adjusted across all 29 conditions.

| Condition | ResNet34 | ViT-S/16 | BH-adjusted *p* |
| --- | --- | --- | --- |
| Clean | **96.29%** | 94.45% | 0.075 (n.s.) |
| Red-edge bands removed (B05–B07) | **83.21%** | 47.74% | 0.015 |
| SWIR bands removed (B11–B12) | **49.59%** | 31.62% | 0.015 |
| Band B06 removed | **91.47%** | 75.58% | 0.015 |
| Sensor noise, 1× | 28.35% | **57.79%** | 0.015 |
| Sensor noise, 5× | 11.91% | **33.63%** | 0.015 |
| Haze, optical depth 0.5 | **93.54%** | 80.28% | 0.023 |

**Takeaway.** Clean accuracy is statistically indistinguishable, but the failure modes differ: ResNet34 degrades far less when spectral bands are lost or the image is hazy, while ViT-S/16 is markedly more robust to signal-dependent sensor noise. 9 of 29 conditions remain significant after FDR correction.

Full table with confidence intervals and effect sizes: [`results/final_stats.csv`](results/final_stats.csv).

<p align="center">
  <img src="results/figures/band_group_mean_std.png" alt="Band group ablation, mean and std over 3 seeds" width="49%">
  <img src="results/figures/noise_mean_std.png" alt="Sensor noise and haze robustness, mean and std over 3 seeds" width="49%">
</p>

## Experiments

| Module | What it does |
| --- | --- |
| `robustness.train` | Trains ResNet34 and ViT-S/16 on RGB EuroSAT. Also holds the shared RGB config (split, model names, checkpoint paths) used by the RGB experiments. |
| `robustness.rgb_corruptions` | Fourier low/high/band-pass filtering, Gaussian, speckle, salt-and-pepper and Poisson noise; per-class and frequency-sensitivity profiles. |
| `robustness.rgb_bands` | Removes, scales and perturbs individual R/G/B channels; per-class band importance. |
| `robustness.saliency` | Grad-CAM (ResNet34) and attention rollout (ViT-S/16) on clean and corrupted images. |
| `robustness.ucmerced_transfer` | EuroSAT models on UC Merced: zero-shot, linear probe, full fine-tune, plus noise and band tests. |
| `robustness.multispectral` | Single-seed 13-band pipeline: wavelength sensitivity curve, calibrated Sentinel-2 noise, haze, striping, cloud shadow. |
| `robustness.multiseed` | 13-band training and evaluation across seeds 42, 123, 456; writes `per_seed_results.csv`. |
| `robustness.stats` | Confidence intervals, paired t-tests, Cohen's d and BH-FDR from the per-seed results. |

## Setup

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

For GPU training, install the PyTorch build for your CUDA version first ([instructions](https://pytorch.org/get-started/locally/)). Check it with:

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

Then download the datasets as described in [`data/README.md`](data/README.md).

## Running

Run everything from the repository root:

```bash
# RGB EuroSAT
python -m robustness.train
python -m robustness.rgb_corruptions
python -m robustness.rgb_bands
python -m robustness.saliency
python -m robustness.ucmerced_transfer

# 13-band EuroSAT, 3 seeds, then statistics
python -m robustness.multiseed
python -m robustness.stats outputs/multiseed/per_seed_results.csv
```

`robustness.stats` with no arguments reproduces `results/final_stats.csv` from the committed `results/per_seed_results.csv`, so the statistics can be checked without a GPU.

Checkpoints, logs and figures go to `outputs/` (git-ignored). Set `ROBUSTNESS_DATA_DIR` or `ROBUSTNESS_OUTPUT_DIR` to use other locations. Training hyperparameters are constants at the top of each module.

## Repository layout

```text
robustness/            experiment code (run with python -m robustness.<module>)
  paths.py             dataset and output locations
results/
  per_seed_results.csv raw 13-band accuracy per seed and condition
  summary_table.csv    mean ± std per model and condition
  final_stats.csv      paired statistics with BH-FDR
  figures/             figures from the multi-seed run
data/                  datasets (not committed; see data/README.md)
docs/pipeline.svg      experiment overview
```

## Datasets and references

- **EuroSAT** — Helber et al., "EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land Use and Land Cover Classification," IEEE JSTARS, 2019.
- **UC Merced Land Use** — Yang and Newsam, "Bag-of-Visual-Words and Spatial Extensions for Land-Use Classification," ACM SIGSPATIAL GIS, 2010.
- Models from [timm](https://github.com/huggingface/pytorch-image-models) on [PyTorch](https://pytorch.org/).

## License

MIT — see [LICENSE](LICENSE).
