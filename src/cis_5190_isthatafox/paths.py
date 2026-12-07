"""Output directory configuration for each pipeline run.

Shared inputs (golden folds, sitemap catalog, Wayback cache) live at the top level of `data/`; generated pools,
samples, results, and logs are isolated under `ROUND` (`v2/`) so earlier artifacts are not overwritten.
"""

from pathlib import Path

ROUND = "v2"
TRAIN_CSV = "url_train.csv"
FOLDS_CSV = Path("data/url_train_folds.csv")  # the golden 5 folds, identical in every round
HF_CACHE = Path("runs/hf_cache")  # pre-trained weights downloaded once
DATA = Path("data") / ROUND
RESULTS = Path("results") / ROUND
FIGURES = RESULTS / "figures"
RUNS = Path("runs") / ROUND  # out-of-fold predictions, checkpoints and logs (git-ignored)
