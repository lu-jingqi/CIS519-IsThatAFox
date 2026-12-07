# News Source Classification from Masked URL Slugs: project code

CIS 4190/5190 Project B. Chenfeng Diao, Jingqi Lu, Xinyuan Liang

This folder is a snapshot of the project's final round: the code, the data it reads and writes, the result tables
and figures, and the submitted model. Every command below runs from this folder.

## Environment setup with uv

Use Python **3.11**, as specified in `.python-version`. Dependencies are declared
in `pyproject.toml` and pinned in `uv.lock`.

### 1. Install uv

macOS / Linux:

```sh
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Windows (PowerShell):

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Reopen your terminal after installation, then check `uv --version`.
See the [official installation guide](https://docs.astral.sh/uv/getting-started/installation/).

### 2. Install dependencies

```sh
uv sync --locked
```

`uv sync --locked` creates a local `.venv/`, installs the locked dependencies,
and downloads Python 3.11 automatically if needed.

### 3. Run code in the project environment

```sh
uv run --locked python --version
uv run --locked python -c "import torch, numpy, pandas, sklearn; print('Environment OK'); print('CUDA available:', torch.cuda.is_available())"
```

`uv run` uses the project environment without manual activation. A GPU is not
required for the baseline; CUDA availability depends on your hardware, driver,
and installed PyTorch build.

For VS Code, select `.venv/bin/python` (macOS / Linux) or
`.venv\Scripts\python.exe` (Windows) using **Python: Select Interpreter**.

## Layout

Everything the code generates belongs to a round, set in `src/cis_5190_isthatafox/paths.py`. This snapshot holds
the final round, `v2`:

| content | location |
| :--- | :--- |
| leaderboard submission | `model.py`, `preprocess.py`, `model.pt` |
| candidate pool, training sets, Hugging Face export | `data/v2/` |
| result tables and figures | `results/v2/`, `results/v2/figures/` |
| out-of-fold predictions and logs | `runs/v2/` |
| inputs shared by every round | `url_train.csv`, `data/url_train_folds.csv`, `data/raw/sitemap_urls.csv.gz`, `data/livenews/raw/` |

`model.pt` is the hybrid trained on `url_train.csv` plus `data/v2/train_aligned_60k.csv`, the model on the
leaderboard. `eval_project_b.py` and `url_train.csv` are the course's files, unchanged.

Left out to keep the snapshot small: the cached sitemap XML (the catalog built from it, `sitemap_urls.csv.gz`, is
here, and the XML is published with the dataset on Hugging Face), the intermediate checkpoints of `runs/v2/`, and the pre-trained weights in `runs/hf_cache/`, which are
downloaded again on first use.

## Data pipeline (Pillar 1: distribution-aligned dataset)

Run from this folder:

```sh
uv run --locked cis-5190-isthatafox pool sample cv
uv run --locked pytest
```

| step | reads | writes |
| :--- | :--- | :--- |
| `folds` | `url_train.csv` | `data/url_train_folds.csv`: the golden 5-fold split (`StratifiedGroupKFold`, grouped by `masked_slug`, seed 42). Already in the repository; a rerun reproduces it exactly |
| `crawl` | Fox/NBC XML sitemaps, the Wayback Machine CDX index | `data/raw/` (cached sitemap XML and `sitemap_urls.csv.gz`) and `data/livenews/raw/` (cached CDX pages). No requests once both caches exist |
| `pool` | the two above | `data/v2/url_train_months.csv` (each `url_train` row matched to its month and source stream) and `data/v2/crawl_pool.csv` (clean candidates, no `masked_slug` shared with `url_train`) |
| `sample` | the two above | `data/v2/train_aligned_{15k,30k,60k}.csv` (nested: 15k ⊂ 30k ⊂ 60k), `data/v2/train_unaligned_30k.csv`, `data/v2/hf_dataset/`, `data/v2/dataset_summary.json`, `results/v2/dataset_composition.csv`, `results/v2/dataset_alignment.csv` |
| `cv` | folds + samples | official baseline and TF-IDF + LR on every data variant: `results/v2/metrics.csv` and per-row predictions `runs/v2/oof_<variant>_baselines.csv` |

`cis_5190_isthatafox.mask.mask_slug` is the canonical masking function: identical to
`eval_project_b._hide_answers` on every `url_train.csv` row and idempotent, so `preprocess.py` can reuse it.
`pool`, `sample` and `cv` run offline from the files in this snapshot; `crawl` would download the sitemaps again, because
their cached XML is not included. The crawler only requests sitemap XML and CDX index pages, checks every sitemap URL against robots.txt, and never
fetches article pages.

What the matching found (numbers in `data/v2/dataset_summary.json`):

- 98.5% of `url_train`'s NBC URLs and 83.1% of its Fox URLs match a sitemap entry exactly. Fox's 122
  `/live-news/` URLs are in no sitemap (`type=liveblogs` is empty), so `livenews.py` lists that section from the
  Wayback Machine's CDX index and dates each live blog by its first capture; 120 of the 122 are found there.
  Live blogs are one more Fox stream (`content_type = liveblog`) of the same catalog, filtered and sampled by the
  same rules as every sitemap stream.
- `url_train` was drawn per stream from specific months: Fox articles from 2023-12, 2024-01 and
  2025-08..11; NBC articles from 2025-07..11; NBC videos from 12 months between 2023-01 and 2025-11; NBC
  slideshows and select pages from their whole archives. It ends in 2025-11, so the 15% temporal hedge
  covers 2025-12..2026-10.
- Month weights are therefore computed per stream. `train_aligned_15k` and `train_aligned_30k` match
  `url_train` closely; `train_aligned_60k` uses up several streams (all live blogs, all select pages) and
  `url_train`'s months for several sections, so it is only partly aligned.

## Model training & evaluation (Pillar 3: zero-dependency hybrid classifier)

`preprocess.py` and `model.py` at the repository root are standalone leaderboard submission files (Python stdlib +
`torch` only). One `train` run does the golden 5-fold CV of both branches, fits the fusion on out-of-fold margins,
trains on all rows and exports an fp16 checkpoint:

```sh
uv run --locked python -m cis_5190_isthatafox.train --metrics-out results/v2/metrics.csv
uv run --locked python -m cis_5190_isthatafox.train --metrics-out results/v2/metrics.csv --extra-csv data/v2/train_aligned_30k.csv
```

The first line trains on `url_train` alone; `--extra-csv` (any CSV with a `url` column) adds crawled URLs to every
training fold and to the full-data export, while validation stays on the golden folds. A run writes
`runs/v2/oof_<variant>_<arch>x<seeds>.csv` and `runs/v2/model_<variant>_<arch>x<seeds>.pt` (override with `--out`).
Check a checkpoint the way the leaderboard does, and run the submission tests against the root `model.pt`:

```sh
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 uv run --locked python eval_project_b.py --model model.py --preprocess preprocess.py --csv url_train.csv --weights model.pt
uv run --no-sync --with pytest --with transformers pytest
```

## Encoder comparison, analyses and figures

```sh
USE_HUB_KERNELS=NO uv run --no-sync --with transformers python -m cis_5190_isthatafox.encoders fit
USE_HUB_KERNELS=NO uv run --no-sync --with transformers python -m cis_5190_isthatafox.encoders cost
uv run --locked python -m cis_5190_isthatafox.encoders table
uv run --locked python -m cis_5190_isthatafox.analysis cms drift sections paired gap
uv run --no-sync --with matplotlib python -m cis_5190_isthatafox.plots
```

| command | needs | writes |
| :--- | :--- | :--- |
| `encoders fit [name ...]` | `data/v2/train_aligned_30k.csv` | one file per candidate, learning rate and fold in `runs/v2/encoders/`; an interrupted run resumes |
| `encoders cost` | an otherwise idle CPU | `runs/v2/encoders/cost.csv`: parameters and CPU seconds per branch |
| `encoders table` | the two above and the `+aligned_30k` run of `train` | `results/v2/encoder_comparison.csv` |
| `analysis cms drift` | `data/v2/crawl_pool.csv` (trains models) | `results/v2/ablation_cms.csv`, `results/v2/temporal_drift.csv` |
| `analysis sections paired` | every `cv` and `train` run, `encoders fit electra_small electra_base` | `results/v2/section_breakdown.csv`, `results/v2/paired_tests.csv` |
| `analysis gap` | the `+aligned_30k` and `+aligned_60k` runs of `train`; the validation stage's samples, `runs/` files and root `model.pt` (read only) | `results/v2/leaderboard_gap.csv`: projected hidden-test accuracy per checkpoint |
| `plots [fig1 ... fig5]` | the tables above | `results/v2/figures/*.{pdf,png}`, drawn at 7.2 in print width |

`analysis gap` is the one command that does not run from this snapshot: it reads the validation stage's files and
the intermediate checkpoints, which are not included. Its output, `results/v2/leaderboard_gap.csv`, is.
