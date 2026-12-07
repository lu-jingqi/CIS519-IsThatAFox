# News Source Classification from Masked URL Slugs

CIS 4190/5190 Project B (Fox News vs. NBC News). Team: Jingqi Lu, Xinyuan Liang, Chenfeng Diao.

Hugging Face dataset: [jingqi-lu/fox-nbc-url-slugs](https://huggingface.co/datasets/jingqi-lu/fox-nbc-url-slugs)

This repository contains the data pipeline, curated datasets, evaluation scripts, report figures, and standalone leaderboard submission (`model.py`, `preprocess.py`, `model.pt`) for binary news-source classification from masked URL slugs.

## Results

All internal metrics are 5-fold cross-validation accuracies on the 4,800 course-provided URLs (`StratifiedGroupKFold`, grouped by `masked_slug`, crawled URLs added to training folds only).

| Model | Sample (4.8k) | +15k aligned | +30k uniform | +30k aligned | +60k aligned |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Official baseline | 74.46% | 81.90% | 81.62% | 83.62% | 84.33% |
| TF-IDF + LR | 81.62% | 85.79% | 85.31% | 87.06% | 88.38% |
| Hashed n-gram | 84.17% | 86.56% | 86.44% | 88.21% | 89.02% |
| ELECTRA-small × 2 | 84.94% | 88.69% | 88.69% | 89.98% | 90.81% |
| **Hybrid (submitted)** | **86.25%** | **89.33%** | **89.54%** | **90.38%** | **91.13%** |

The submitted model (`model.pt`, 56.7 MiB, trained on `url_train.csv` plus 60,000 aligned URLs) reaches **99.24%** accuracy on the 8,000-row course leaderboard in **20.66 s** on CPU (7-minute limit).

## Environment setup

This project uses Python **3.11** (`.python-version`) managed with `uv`. Dependencies are declared in `pyproject.toml` and pinned in `uv.lock`.

### 1. Install uv

macOS / Linux:

```sh
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Windows (PowerShell):

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Reopen your terminal and check `uv --version` (see the [uv installation guide](https://docs.astral.sh/uv/getting-started/installation/)).

### 2. Install dependencies

```sh
uv sync --locked
```

### 3. Verify the environment

```sh
uv run --locked python --version
uv run --locked python -c "import torch, numpy, pandas, sklearn; print('Environment OK'); print('CUDA available:', torch.cuda.is_available())"
```

CPU is sufficient for inference, evaluation, data sampling, and running tests; a GPU is recommended for fine-tuning the Transformer encoders.

## Repository layout

Generated outputs are stored under `v2/` (configured in `src/cis_5190_isthatafox/paths.py`):

| Content | Path |
| :--- | :--- |
| Standalone leaderboard submission | `model.py`, `preprocess.py`, `model.pt` |
| Course evaluator and sample data | `eval_project_b.py`, `url_train.csv` |
| Shared inputs (golden folds, sitemap catalog, Wayback cache) | `data/url_train_folds.csv`, `data/raw/sitemap_urls.csv.gz`, `data/livenews/raw/` |
| Candidate pool, training sets, Hugging Face export | `data/v2/` |
| Result tables and report figures | `results/v2/`, `results/v2/figures/` |
| Out-of-fold predictions and run logs | `runs/v2/` |
| Source package and test suite | `src/cis_5190_isthatafox/`, `tests/` |

To keep the repository compact, raw gzipped sitemap XMLs (published under `raw/` in the [Hugging Face dataset](https://huggingface.co/datasets/jingqi-lu/fox-nbc-url-slugs)), intermediate checkpoints, and cached pretrained weights (`runs/hf_cache/`, downloaded automatically during training) are not committed here.

## Data pipeline

Run from the repository root:

```sh
uv run --locked cis-5190-isthatafox pool sample cv
uv run --locked pytest
```

| Step | Reads | Writes |
| :--- | :--- | :--- |
| `folds` | `url_train.csv` | `data/url_train_folds.csv` (5-fold `StratifiedGroupKFold`, grouped by `masked_slug`, seed 42) |
| `crawl` | Fox/NBC XML sitemaps and Wayback CDX index | `data/raw/` (`sitemap_urls.csv.gz` and XML cache) and `data/livenews/raw/` (CDX cache) |
| `pool` | Folds + crawl catalogs | `data/v2/url_train_months.csv` and `data/v2/crawl_pool.csv` (deduplicated, disjoint from `url_train`) |
| `sample` | `url_train_months.csv` + `crawl_pool.csv` | Nested `data/v2/train_aligned_{15k,30k,60k}.csv`, `data/v2/train_unaligned_30k.csv`, `data/v2/hf_dataset/`, `data/v2/dataset_summary.json`, and composition/alignment CSVs in `results/v2/` |
| `cv` | Folds + training samples | Official baseline and TF-IDF + LR metrics (`results/v2/metrics.csv`) and OOF predictions (`runs/v2/`) |

`pool`, `sample`, and `cv` run completely offline from the committed catalog (`data/raw/sitemap_urls.csv.gz`) and Wayback cache (`data/livenews/raw/`). Running `crawl` re-downloads XML sitemaps while checking each URL against `robots.txt` and never fetching article pages. `cis_5190_isthatafox.mask.mask_slug` matches `eval_project_b._hide_answers` on every row of `url_train.csv` and is idempotent, so `preprocess.py` reuses it directly.

Key findings from matching `url_train.csv` against the public catalogs (full numbers in `data/v2/dataset_summary.json`):

- 98.5% of NBC URLs and 83.1% of Fox URLs match a public XML sitemap entry. Fox's 122 `/live-news/` URLs are absent from its sitemap (`type=liveblogs` is empty), so `livenews.py` queries the Wayback Machine CDX index and dates each live blog by first capture (matching 120 of 122).
- `url_train.csv` concentrates in specific months per content stream and ends in 2025-11. The sampler matches per-stream section and month distributions (85% weight) and reserves 15% for 2025-12 through 2026-10 in case the hidden test set includes newer URLs.
- `train_aligned_15k` and `train_aligned_30k` match `url_train.csv` closely; `train_aligned_60k` exhausts smaller streams (all 979 Fox live blogs and 3,645 NBC Select pages) and redistributes the remaining quota.

## Model training and evaluation

`preprocess.py` and `model.py` depend only on the Python standard library and PyTorch; the WordPiece vocabulary and both fp16 branches are packed inside `model.pt`. Each training run performs 5-fold CV for both branches, fits logistic fusion on out-of-fold margins, retrains on all rows, and exports an fp16 checkpoint:

```sh
uv run --locked python -m cis_5190_isthatafox.train --metrics-out results/v2/metrics.csv
uv run --locked python -m cis_5190_isthatafox.train --metrics-out results/v2/metrics.csv --extra-csv data/v2/train_aligned_60k.csv
```

Verify the submitted weights with the official evaluator and full test suite (including Hugging Face `transformers` equivalence tests):

```sh
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 uv run --locked python eval_project_b.py --model model.py --preprocess preprocess.py --csv url_train.csv --weights model.pt
uv run --no-sync --with pytest --with transformers pytest
```

## Encoder comparison, analyses, and figures

```sh
USE_HUB_KERNELS=NO uv run --no-sync --with transformers python -m cis_5190_isthatafox.encoders fit
USE_HUB_KERNELS=NO uv run --no-sync --with transformers python -m cis_5190_isthatafox.encoders cost
uv run --locked python -m cis_5190_isthatafox.encoders table
uv run --locked python -m cis_5190_isthatafox.analysis cms drift sections paired
uv run --no-sync --with matplotlib python -m cis_5190_isthatafox.plots
```

| Command | Purpose | Output |
| :--- | :--- | :--- |
| `encoders fit [name ...]` | 5-fold fine-tuning of candidate encoders on `+aligned_30k` (resumable per fold) | `runs/v2/encoders/*.csv` |
| `encoders cost` | 2-thread CPU forward latency and parameter counts (run on an idle CPU) | `runs/v2/encoders/cost.csv` |
| `encoders table` | Aggregates encoder CV accuracy, McNemar tests, CPU time, and fp16 size | `results/v2/encoder_comparison.csv` |
| `analysis cms drift` | CMS artifact ablation (4.8k) and cross-period temporal drift (trained on 2025-H2) | `results/v2/ablation_cms.csv`, `results/v2/temporal_drift.csv` |
| `analysis sections paired` | Per-section accuracy breakdown and exact two-sided McNemar tests | `results/v2/section_breakdown.csv`, `results/v2/paired_tests.csv` |
| `analysis gap` | Projects leaderboard overlap from catalog coverage (uses optional prior-round checkpoints; precomputed table included) | `results/v2/leaderboard_gap.csv` |
| `plots [fig1 ... fig5]` | Generates all report figures (PDF + 300 DPI PNG) from `results/v2/` | `results/v2/figures/` |
