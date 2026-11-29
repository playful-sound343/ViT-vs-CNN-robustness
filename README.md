# ViT vs CNN: Spectral and Corruption Robustness on Remote Sensing Imagery

![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-timm-ee4c2c)
![FastAPI](https://img.shields.io/badge/FastAPI-PostgreSQL-009688)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ed)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

How do a CNN (ResNet34) and a Vision Transformer (ViT-S/16) hold up on satellite imagery when spectral bands go missing or the sensor is noisy? This repository trains both models on EuroSAT (RGB and 13-band Sentinel-2), stress-tests them under controlled corruptions, checks transfer to UC Merced, and compares them with paired statistics across seeds. The trained models are served through a FastAPI + PostgreSQL REST service that runs with Docker Compose ([Serving API](#serving-api)).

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

**Reproduce this table** from the committed per-seed accuracies, without a GPU (CI does this on every push):

```bash
pip install pandas scipy statsmodels
python -m robustness.stats      # results/per_seed_results.csv -> results/final_stats.csv
```

The per-seed accuracies themselves come from `python -m robustness.multiseed`, which trains and evaluates both models on 3 seeds (GPU recommended).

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

## Serving API

The trained 13-band models are deployed as a REST service: **FastAPI** for the API, **PostgreSQL** for prediction history and the study's results, and **Docker Compose** to run it all. Upload a Sentinel-2 tile (or pick a bundled one), optionally damage it the way the study did, and get both models' predictions side by side. Every prediction is stored and can be labelled with the true class to track live accuracy.

![Serving architecture](docs/serving.svg)

### Run it

1. Put the trained checkpoints in `models/`. `robustness.multiseed` writes them as `seed42_ResNet34.pth` and `seed42_ViT-S_16.pth` (in `outputs/multiseed/`).
2. Start the stack:

```bash
cp .env.example .env          # set POSTGRES_PASSWORD and ADMIN_API_KEY
docker compose up --build
```

| URL | What |
| --- | --- |
| http://localhost:8000 | Web UI: pick a tile, damage it, compare both models |
| http://localhost:8000/docs | Interactive REST API docs (OpenAPI) |
| http://localhost:8000/metrics | Prometheus metrics |

Compose starts PostgreSQL, runs a one-shot `migrate` job (Alembic migrations plus an idempotent load of `results/*.csv`), then the API. The API container runs as a non-root user with a health check, and the checkpoints are mounted read-only. Links like `/#sample=Industrial&drop_bands=B11,B12&haze=0.35&run=1` open the UI with a scenario preset and run it.

```bash
# Both models on a bundled tile with the red-edge bands removed and 1x sensor noise
curl -F sample=Forest -F drop_group="Red Edge (B05-B07)" -F noise_severity=1 -F noise_seed=7 \
     -F include_preview=false http://localhost:8000/api/v1/compare

# Your own 13-band EuroSAT_MS tile with one model
curl -F model=vit-s16-seed42 -F file=@Forest_1.tif http://localhost:8000/api/v1/predict
```

### Endpoints

| Method | Path | Description |
| --- | --- | --- |
| `POST` | `/api/v1/predict` | Classify a tile with one model; optional band dropout, band group, haze, sensor noise |
| `POST` | `/api/v1/compare` | Same tile and damage through every loaded model, with true-colour previews |
| `GET` | `/api/v1/predictions` | Prediction history; filter by model, class, corrupted, labelled, compare group; paginated |
| `GET` | `/api/v1/predictions/{id}` | One prediction |
| `PUT` | `/api/v1/predictions/{id}/label` | Record the true class (feeds live accuracy and the confusion matrix) |
| `GET` | `/api/v1/models` · `/models/{slug}` | Registered models with checkpoint SHA-256 and parameter count |
| `GET` | `/api/v1/dataset` | Bands (wavelength, SNR), classes and band groups |
| `GET` | `/api/v1/samples` · `/samples/{name}/preview.png` | Bundled test-split tiles, one per class |
| `GET` | `/api/v1/experiments/conditions` · `/results` | The 29 conditions and the raw per-seed accuracy |
| `GET` | `/api/v1/experiments/summary` | Mean, std, range and drop from clean (SQL view) |
| `GET` | `/api/v1/experiments/statistics` | Paired t-tests with BH-adjusted *p*, effect sizes, CIs |
| `GET` | `/api/v1/experiments/winners` · `/scoreboard` | Winner per condition and per corruption type (window functions) |
| `GET` | `/api/v1/analytics/usage` · `/confusion` | Per-model traffic, mean/p95 latency, live accuracy, confusion counts |
| `POST` | `/api/v1/admin/results/import` | Re-load `results/*.csv` (`X-API-Key`) |
| `POST` | `/api/v1/admin/models/reload` | Reload checkpoints (`X-API-Key`) |
| `DELETE` | `/api/v1/admin/predictions?older_than_days=N` | Retention clean-up (`X-API-Key`) |
| `GET` | `/health` · `/ready` | Liveness · readiness (503 until the database and models are up) |

### Database

The schema is managed by Alembic (`alembic/versions/0001_initial.py`):

- **Normalised reference data:** `datasets`, `bands` and `class_labels` (composite keys), `architectures`, `conditions`.
- **Results:** `seed_results` holds one row per architecture, seed and condition, with a unique constraint and `CHECK (accuracy BETWEEN 0 AND 1)`. `statistical_tests` is loaded from `final_stats.csv`.
- **Serving:** `ml_models` records each loaded checkpoint and its SHA-256. `predictions` stores top-k as JSONB, latency and the damage applied. Composite foreign keys tie the predicted and true class to `class_labels`.
- **Integrity in the database:** a `BEFORE UPDATE` trigger makes `predictions` append-only except for the ground-truth label and notes, and it stamps `labeled_at`.
- **Analytics in SQL views:**
  - `v_condition_summary`: aggregates plus a window function for drop-from-clean.
  - `v_condition_winners`: `rank()` and `lead()` over each condition.
  - `v_model_usage`: `percentile_cont` p95 latency and `FILTER`-based live accuracy.
  - `v_confusion`: confusion counts over labelled predictions.

### Tests

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-dev.txt
docker compose up -d db
pytest -q                                   # creates and drops its own test database
REAL_MODEL_DIR=models pytest -q             # also checks the trained models on every sample
```

The suite (48 tests) covers:
- validation and error codes
- upload formats
- reproducible noise
- the append-only trigger and foreign keys
- that the SQL views reproduce `final_stats.csv`
- idempotent re-import and admin auth
- that the Alembic migration matches the ORM models

CI runs the tests against a PostgreSQL service and builds the Docker image.

### Deploying

The image runs on any Docker host or container platform (Render, Railway, Fly.io, ECS, Cloud Run, and so on):

- Point `DATABASE_URL` at a managed PostgreSQL instance and run `python -m app.cli init` as the release or pre-deploy command.
- Provide the weights either as a mounted volume at `/models` or by setting `MODEL_BASE_URL` (for example a GitHub release URL). Missing checkpoints are then downloaded at startup.
- Set `ADMIN_API_KEY`, set `CORS_ORIGINS` if another site calls the API, and terminate TLS at the platform's load balancer. The container honours `PORT` and `WEB_CONCURRENCY`; each worker holds both models in memory (about 500 MB per worker with one seed loaded).

## Repository layout

```text
robustness/            experiment code (run with python -m robustness.<module>)
  sentinel2.py         band metadata, corruptions and model builders shared with the API
  paths.py             dataset and output locations
app/                   FastAPI service
  routers/             predict, predictions, experiments, analytics, admin, catalog
  inference.py         model registry, tile decoding, corruption pipeline
  models.py · seed.py  SQLAlchemy schema and idempotent CSV loader
  static/index.html    web UI
alembic/               migrations (tables, trigger, SQL views)
tests/                 unit and API tests (PostgreSQL)
samples/               one 13-band test-split tile per class
results/
  per_seed_results.csv raw 13-band accuracy per seed and condition
  summary_table.csv    mean ± std per model and condition
  final_stats.csv      paired statistics with BH-FDR
  figures/             figures from the multi-seed run
data/                  datasets (not committed; see data/README.md)
docs/                  pipeline and serving diagrams
Dockerfile · docker-compose.yml
```

## Datasets and references

- **EuroSAT** — Helber et al., "EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land Use and Land Cover Classification," IEEE JSTARS, 2019.
- **UC Merced Land Use** — Yang and Newsam, "Bag-of-Visual-Words and Spatial Extensions for Land-Use Classification," ACM SIGSPATIAL GIS, 2010.
- Models from [timm](https://github.com/huggingface/pytorch-image-models) on [PyTorch](https://pytorch.org/).

## License

MIT — see [LICENSE](LICENSE).
