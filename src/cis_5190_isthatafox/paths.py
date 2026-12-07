"""Where a pipeline round reads and writes.

Inputs that every round shares stay where the validation stage put them. Everything a round produces goes to its
own `ROUND` folders, so the validation-stage files directly under `data/`, `results/` and `runs/` are never rewritten.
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
