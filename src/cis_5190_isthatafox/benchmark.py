"""Baseline benchmarks (Official Hashed NN Baseline + TF-IDF LR), 5-fold CV on the golden folds.

Crawled rows only ever join the training side; accuracy is always measured on `url_train` folds.
"""

import hashlib
import re
import time
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline, make_union
from torch import nn

METRIC_COLUMNS = ["model", "data_variant", "n_train", "fold", "acc", "infer_ms"]
LABELS = ("FoxNews", "NBC")


def tfidf_lr():
    words = TfidfVectorizer(token_pattern=r"[^/-]+", ngram_range=(1, 2), sublinear_tf=True)
    chars = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True)
    return make_pipeline(make_union(words, chars), LogisticRegression(C=10, max_iter=2000))


def _baseline_bag(slugs: list[str], num_buckets: int = 50000) -> list[list[int]]:
    tokens = (re.sub(r"[^a-z0-9]+", " ", slug.lower()).split() for slug in slugs)
    return [[int(hashlib.md5(t.encode()).hexdigest(), 16) % num_buckets for t in bag] or [0] for bag in tokens]


def _padded_bags(slugs: list[str], device: str, pad_id: int = 50000) -> tuple[torch.Tensor, torch.Tensor]:
    bags = _baseline_bag(slugs, pad_id)
    lengths = torch.tensor([len(b) for b in bags], dtype=torch.float32, device=device).unsqueeze(1)
    rows = [torch.tensor(b, dtype=torch.long) for b in bags]
    padded = nn.utils.rnn.pad_sequence(rows, batch_first=True, padding_value=pad_id).to(device)
    return padded, lengths


def predict_official_baseline(train_df: pd.DataFrame, val_df: pd.DataFrame, seed: int = 42) -> tuple[np.ndarray, float]:
    """Exact reproduction of `tested baseline/train_baseline.py` (50k MD5 mean-bag -> 128 ReLU -> 2, 5 epochs Adam)."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    emb = nn.Embedding(50001, 128, padding_idx=50000).to(device)
    with torch.no_grad():
        emb.weight[:50000].copy_(nn.EmbeddingBag(50000, 128, mode="mean").weight)
    fc = nn.Sequential(nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 2)).to(device)
    opt = torch.optim.Adam([*emb.parameters(), *fc.parameters()], lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()

    tr_ids, tr_len = _padded_bags(train_df.masked_slug.tolist(), device)
    y_tr = torch.tensor(train_df.label.map(LABELS.index).to_numpy(), dtype=torch.long, device=device)
    for _ in range(5):
        perm = torch.from_numpy(np.random.permutation(len(tr_ids))).to(device)
        for idx in perm.split(64):
            opt.zero_grad(set_to_none=True)
            mean_vec = emb(tr_ids[idx]).sum(1) / tr_len[idx]
            loss_fn(fc(mean_vec), y_tr[idx]).backward()
            opt.step()

    emb_cpu, fc_cpu = emb.cpu().eval(), fc.cpu().eval()
    val_slugs = val_df.masked_slug.tolist()
    start = time.perf_counter()
    with torch.no_grad():
        v_ids, v_len = _padded_bags(val_slugs, "cpu")
        preds = fc_cpu(emb_cpu(v_ids).sum(1) / v_len).argmax(dim=-1).numpy()
    infer_ms = 1000 * (time.perf_counter() - start) / len(val_slugs)
    return preds, infer_ms


def eval_official_baseline(train_df: pd.DataFrame, val_df: pd.DataFrame, seed: int = 42) -> tuple[float, float]:
    preds, infer_ms = predict_official_baseline(train_df, val_df, seed=seed)
    return float((preds == val_df.label.map(LABELS.index).to_numpy()).mean()), infer_ms


def cross_validate(folds: pd.DataFrame, extra: pd.DataFrame) -> pd.DataFrame:
    """`folds` plus each row's out-of-fold label and CPU milliseconds per baseline; `extra` only ever trains."""
    oof = folds.assign(official_baseline="", tfidf_lr="", ms_official_baseline=0.0, ms_tfidf_lr=0.0, n_train=0)
    for fold in range(5):
        train, held_out = pd.concat([folds[folds.fold != fold], extra]), folds.fold == fold
        preds, ms_official = predict_official_baseline(train, folds[held_out], seed=42)
        model = tfidf_lr().fit(train.masked_slug, train.label)
        start = time.perf_counter()
        oof.loc[held_out, "tfidf_lr"] = model.predict(folds.masked_slug[held_out])
        oof.loc[held_out, "ms_tfidf_lr"] = 1000 * (time.perf_counter() - start) / held_out.sum()
        oof.loc[held_out, "official_baseline"] = np.array(LABELS)[preds]
        oof.loc[held_out, "ms_official_baseline"] = ms_official
        oof.loc[held_out, "n_train"] = len(train)
    return oof


def score(oof: pd.DataFrame, variant: str) -> pd.DataFrame:
    """One metrics row per (baseline, fold)."""
    rows = []
    for fold, held_out in oof.groupby("fold"):
        for name in ("official_baseline", "tfidf_lr"):
            accuracy = (held_out[name] == held_out.label).mean()
            rows.append((name, variant, held_out.n_train.iloc[0], fold, accuracy, held_out[f"ms_{name}"].iloc[0]))
    return pd.DataFrame(rows, columns=METRIC_COLUMNS)


def upsert(metrics: pd.DataFrame, out_csv: Path) -> None:
    """Write metrics rows into `out_csv`, replacing rows with the same (model, data_variant, fold)."""
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    if out_csv.exists():
        key = ["model", "data_variant", "fold"]
        metrics = pd.concat([pd.read_csv(out_csv), metrics]).drop_duplicates(key, keep="last")
    metrics.to_csv(out_csv, index=False)


def mcnemar(before: pd.Series, after: pd.Series) -> tuple[int, int, float]:
    """`(gained, lost, p)` between two per-row correctness columns: rows fixed, rows broken, exact two-sided p-value."""
    gained, lost = int((after & ~before).sum()), int((before & ~after).sum())
    n = gained + lost
    return gained, lost, min(1.0, 2 * sum(comb(n, i) for i in range(min(gained, lost) + 1)) / 2**n)
