"""Exploratory analyses: CMS artifact ablation, temporal drift, per-section accuracy, paired tests, leaderboard gap.

Run from the repository root: `uv run --locked python -m cis_5190_isthatafox.analysis cms drift sections paired gap`.
`cms` and `drift` train models; `sections`, `paired` and `gap` only read what `cli cv`, `train` and `encoders fit`
left in `runs/v2/` (`gap` also reads the validation stage's files, as a check against its leaderboard score).
Every table lands in `results/v2/` for the report and `plots.py`.
"""

import argparse
import re
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import model as sub

from . import benchmark, encoders, sample, splits, train
from .paths import DATA, RESULTS, RUNS, TRAIN_CSV

VARIANTS = ("url_train_4.8k", "+aligned_15k", "+aligned_30k", "+aligned_60k", "+unaligned_30k")
FINALISTS = ("+aligned_30k", "+aligned_60k")  # the two candidate training sets of the final model
OLD_OOF = "runs/oof_+aligned_{}_small.csv"  # the validation stage's runs, read as a check of `gap`
GAP_CASES = (  # checkpoint, data folder, sample its ELECTRA saw, sample its n-gram saw, out-of-fold margins
    ("model.pt", Path("data"), "30k", "60k", OLD_OOF.format("30k")),  # scored 0.974 on the leaderboard
    ("runs/model_aligned_30k_small.pt", Path("data"), "30k", "30k", OLD_OOF.format("30k")),
    ("runs/model_aligned_60k_small.pt", Path("data"), "60k", "60k", OLD_OOF.format("60k")),
    (f"{RUNS}/model_+aligned_30k_smallx2.pt", DATA, "30k", "30k", f"{RUNS}/oof_+aligned_30k_smallx2.csv"),
    (f"{RUNS}/model_+aligned_60k_smallx2.pt", DATA, "60k", "60k", f"{RUNS}/oof_+aligned_60k_smallx2.csv"),
)
SEEN_BY = ("both", "electra_only", "ngram_only")
SEEN_ROWS = 5000
CLITIC_RE = re.compile(r"\b([a-z]{2,})-(s|d|ll|ve|re)\b|\b([a-z]*n)-(t)\b|\b(i)-(m)\b")
TRAILING_STUB_RE = re.compile(r"-[a-z]$")


def merge_apostrophes(slug: str) -> str:
    """Collapse NBC's hyphenated apostrophe clitics (`trump-s -> trumps`, `don-t -> dont`) into Fox's style."""
    core = slug.lstrip("/")
    merged = CLITIC_RE.sub(lambda m: "".join(g for g in m.groups() if g), core)
    return "/" + merged


def scrub_cms_artifacts(slug: str, cap: int = 65) -> str:
    """Remove both apostrophe splits and the 70-char truncation asymmetry via uniform word-boundary capping."""
    core = merge_apostrophes(slug).lstrip("/")
    if len(core) >= 62:
        core = TRAILING_STUB_RE.sub("", core)
    if len(core) > cap:
        cut = core[:cap].rsplit("-", 1)[0]
        core = cut if cut else core[:cap]
    return "/" + core


def featurize_no_length(slug: str) -> tuple[list[int], list[float]]:
    """`model.featurize` without the `L:` length-bucket group, isolating lexical and character surface cues."""
    core = slug.lstrip("/")
    words = [w for w in core.split("-") if w]
    padded, text = ["<s>", *words, "</s>"], f"^{core}$"
    groups = (
        dict.fromkeys("w:" + " ".join(padded[i : i + n]) for n in (1, 2, 3) for i in range(len(padded) - n + 1)),
        dict.fromkeys("c:" + text[i : i + n] for n in (3, 4, 5) for i in range(len(text) - n + 1)),
    )
    ids, weights = [], []
    for group in groups:
        ids.extend(zlib.crc32(f.encode("utf-8")) & (sub.NUM_BUCKETS - 1) for f in group)
        weights.extend(len(group) ** -0.5 for _ in group)
    return ids, weights


def run_cms_ablation(folds: pd.DataFrame, vocab: list[str]) -> pd.DataFrame:
    """Experiment B: 5-fold CV across raw slugs, apostrophe-normalized slugs, and fully de-artifacted slugs."""
    regimes = {
        "1_raw_slug": (lambda s: s, True),
        "2_no_apostrophe": (merge_apostrophes, True),
        "3_no_cms_artifacts": (scrub_cms_artifacts, False),
    }
    device = "cuda" if torch.cuda.is_available() else "cpu"
    args = argparse.Namespace(arch="small", num_seeds=1, epochs=6, lr=1e-4, device=device)
    orig_featurize = sub.featurize
    scores = []
    try:
        for regime, (transform, keep_len) in regimes.items():
            sub.featurize = orig_featurize if keep_len else featurize_no_length
            transformed = folds.assign(masked_slug=folds.masked_slug.map(transform))
            scores.append(benchmark.score(benchmark.cross_validate(transformed, transformed.iloc[:0]), regime))
            oof = train.cross_validate(transformed, transformed.iloc[:0], vocab, args)
            scores.append(train.score(oof, "small", regime))
    finally:
        sub.featurize = orig_featurize
    df = pd.concat(scores).rename(columns={"data_variant": "regime"})[["regime", "model", "fold", "acc"]]
    df.to_csv(RESULTS / "ablation_cms.csv", index=False)
    return df


def run_temporal_drift(pool: pd.DataFrame, vocab: list[str]) -> pd.DataFrame:
    """Experiment C: train on `url_train`'s core era (2025-H2) and measure accuracy across past & future periods."""
    rng = np.random.default_rng(42)
    windows = [
        ("2023-H2", "2023-07", "2023-12"),
        ("2024-H1", "2024-01", "2024-06"),
        ("2024-H2", "2024-07", "2024-12"),
        ("2025-H1", "2025-01", "2025-06"),
        ("2025-H2\n(In-Period)", "2025-07", "2025-12"),
        ("2026-H1", "2026-01", "2026-06"),
        ("2026-Q3", "2026-07", "2026-10"),
    ]
    articles = pool[pool.content_type == "article"].copy()
    anchor = articles[(articles.month >= "2025-07") & (articles.month <= "2025-12")]
    test_in = anchor.groupby("label").sample(1000, random_state=rng)
    train_pool = anchor[~anchor.masked_slug.isin(test_in.masked_slug)]
    n_train_each = min(7500, train_pool.label.value_counts().min())
    train_df = train_pool.groupby("label").sample(n_train_each, random_state=rng).reset_index(drop=True)

    eval_sets = {"2025-H2\n(In-Period)": test_in.reset_index(drop=True)}
    used_slugs = set(train_df.masked_slug) | set(test_in.masked_slug)
    for label, start_m, end_m in windows:
        if label in eval_sets:
            continue
        fresh = ~articles.masked_slug.isin(used_slugs)
        sub_pool = articles[(articles.month >= start_m) & (articles.month <= end_m) & fresh]
        n_each = min(1000, sub_pool.label.value_counts().min())
        eval_sets[label] = sub_pool.groupby("label").sample(n_each, random_state=rng).reset_index(drop=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    args = argparse.Namespace(arch="small", num_seeds=1, epochs=5, lr=1e-4, device=device)
    # Fit a small validation split from train_df for fusion weights
    val_hold = train_df.groupby("label").sample(800, random_state=rng)
    fit_df = train_df[~train_df.index.isin(val_hold.index)].reset_index(drop=True)

    tfidf = benchmark.tfidf_lr().fit(train_df.masked_slug, train_df.label)
    ngram_fit, nets_fit = train.train_branches(fit_df, vocab, args)
    cal_model = train.assemble(ngram_fit, nets_fit, vocab)
    ze_val, zn_val = cal_model.margins(val_hold.masked_slug.tolist())
    fusion = train.fit_fusion(val_hold.assign(z_electra=ze_val.numpy(), z_ngram=zn_val.numpy()))

    ngram_full, nets_full = train.train_branches(train_df, vocab, args)
    hybrid_model = train.assemble(ngram_full, nets_full, vocab)
    hybrid_model.fusion.copy_(torch.tensor(fusion))

    rows = []
    for idx, (period, _, _) in enumerate(windows):
        ev = eval_sets[period]
        is_nbc = (ev.label == "NBC").to_numpy()
        acc_base, _ = benchmark.eval_official_baseline(train_df, ev, seed=42)
        acc_tfidf = float((tfidf.predict(ev.masked_slug) == ev.label).mean())
        ze, zn = hybrid_model.margins(ev.masked_slug.tolist())
        w1, w2, b = fusion
        rows.extend([
            (idx, period, "official_baseline", len(ev), acc_base),
            (idx, period, "tfidf_lr", len(ev), acc_tfidf),
            (idx, period, "crc32_ngram", len(ev), float(((zn.numpy() >= 0) == is_nbc).mean())),
            (idx, period, "electra_small", len(ev), float(((ze.numpy() >= 0) == is_nbc).mean())),
            (idx, period, "hybrid", len(ev), float((((w1 * ze + w2 * zn + b).numpy() >= 0) == is_nbc).mean())),
        ])
    df = pd.DataFrame(rows, columns=["period_idx", "period", "model", "n_eval", "acc"])
    df.to_csv(RESULTS / "temporal_drift.csv", index=False)
    return df


def judged(variant: str) -> pd.DataFrame:
    """Per golden row: is the out-of-fold prediction of each of the five models right when trained on `variant`?"""
    baselines = pd.read_csv(RUNS / f"oof_{variant}_baselines.csv")
    right = pd.DataFrame({name: baselines[name] == baselines.label for name in ("official_baseline", "tfidf_lr")})
    ours = train.correct(pd.read_csv(RUNS / f"oof_{variant}_smallx2.csv"))
    return right.join(ours.rename(columns={"electra": "electra_small"}))


def run_section_breakdown() -> pd.DataFrame:
    """Experiment D: out-of-fold accuracy per `url_train` section with at least 45 rows, for both finalists.

    NBC files general news under both `/news/` and `/us-news/`, so the two form one bucket.
    """
    folds = pd.read_csv(RUNS / f"oof_{FINALISTS[0]}_baselines.csv")
    section = folds.section.replace({"us-news": "news + us-news", "news": "news + us-news", "": "root"})
    major = section.map(section.value_counts()) >= 45
    nbc_share = (folds.label[major] == "NBC").groupby(section[major]).mean()
    tables = []
    for variant in FINALISTS:
        right = judged(variant)[major].groupby(section[major])
        table = right.mean().assign(n=right.size(), nbc_share=nbc_share, data_variant=variant)
        tables.append(table.sort_values("hybrid").rename_axis("section").reset_index())
    df = pd.concat(tables)
    df = df[["data_variant", "section", "n", "nbc_share", *df.columns[1:6]]]
    df.to_csv(RESULTS / "section_breakdown.csv", index=False)
    return df


def run_paired_tests() -> pd.DataFrame:
    """Exact McNemar tests on the golden rows: is `after` right where `before` was wrong, and vice versa?

    Every pair is tested on all 4,800 rows (`folds` 0-4). ELECTRA-base had two learning rates tried on fold 0, so
    its pairs are also tested on folds 1-4, which had no part in that choice.
    """
    right = {f"{model} @ {variant}": column for variant in VARIANTS for model, column in judged(variant).items()}
    main = pd.read_csv(encoders.MAIN_OOF)
    for name in ("electra_small", "electra_base"):
        judged_one = train.correct(main.assign(z_electra=encoders.chosen(name, main)[0]))
        right[f"{name}, 1 seed @ +aligned_30k"] = judged_one.electra
        right[f"hybrid of {name}, 1 seed @ +aligned_30k"] = judged_one.hybrid
    pairs = []  # question, before, after
    for model in judged(VARIANTS[0]):
        pairs.append(("aligned vs unaligned sampling", f"{model} @ +unaligned_30k", f"{model} @ +aligned_30k"))
        steps = zip(VARIANTS[:3], VARIANTS[1:4])
        pairs += [("more crawled rows", f"{model} @ {smaller}", f"{model} @ {larger}") for smaller, larger in steps]
    for variant in FINALISTS:
        pairs.append(("fusion vs one branch", f"crc32_ngram @ {variant}", f"hybrid @ {variant}"))
        pairs.append(("fusion vs one branch", f"electra_small @ {variant}", f"hybrid @ {variant}"))
    base = []  # the pairs that involve ELECTRA-base
    one_seed = (("electra_small", "{}, 1 seed @ +aligned_30k"), ("hybrid", "hybrid of {}, 1 seed @ +aligned_30k"))
    for ours, label in one_seed:
        small, larger = label.format("electra_small"), label.format("electra_base")
        pairs.append(("2 seeds vs 1 seed", small, f"{ours} @ +aligned_30k"))
        base.append(("base vs small, 1 seed each", small, larger))
        base.append(("base vs our small x 2", f"{ours} @ +aligned_30k", larger))
    scoped = [(*pair, "0-4", main.fold >= 0) for pair in pairs + base]
    scoped += [(*pair, "1-4", main.fold >= 1) for pair in base]
    rows = []
    for question, before, after, folds, scope in scoped:
        was, now = right[before][scope], right[after][scope]
        rows.append((question, folds, before, after, was.mean(), now.mean(), *benchmark.mcnemar(was, now)))
    columns = ["question", "folds", "before", "after", "acc_before", "acc_after", "gained", "lost", "p_value"]
    df = pd.DataFrame(rows, columns=columns)
    df.to_csv(RESULTS / "paired_tests.csv", index=False)
    return df


def run_leaderboard_gap() -> pd.DataFrame:
    """Why the leaderboard beats cross-validation: a hidden test row is often one of our crawled training rows.

    Assumes the hidden test set was drawn like `url_train`. Cross-validation drops every crawled row that shares a
    masked slug with `url_train`; test rows cannot be dropped, so one that a source lists sits in the pool and was
    sampled at the rate of its stratum. Each `url_train` row stands in for the test rows of its stratum: its chance
    of having been trained on is the sampled share of that stratum's pool rows (0 when no source lists the row).
    The projection weighs the checkpoint's accuracy on a sample of its own crawled training rows by that chance
    and the row's own out-of-fold correctness by the rest. The first case is the checkpoint whose leaderboard
    score is known; its two branches saw different samples, so its rows come in three kinds.
    """
    rows = []
    for checkpoint, data, by_electra, by_ngram, oof_csv in GAP_CASES:
        given, pool = pd.read_csv(data / "url_train_months.csv"), pd.read_csv(data / "crawl_pool.csv")
        given["group"], pool["group"] = sample.section_group(given, given), sample.section_group(pool, given)
        samples = (pd.read_csv(data / f"train_aligned_{size}.csv") for size in (by_electra, by_ngram))
        electra, ngram = (pool.url.isin(drawn.url) for drawn in samples)
        pool["seen_by"] = np.select([electra & ngram, electra, ngram], SEEN_BY, "")
        in_stratum = pool.groupby(sample.STRATUM).size()
        submission = sub.Model(checkpoint)
        unseen_right = train.correct(pd.read_csv(oof_csv)).hybrid
        chance = pd.DataFrame(0.0, index=given.index, columns=SEEN_BY)
        accuracy = pd.Series(np.nan, index=SEEN_BY)
        for kind, trained_on in pool[pool.seen_by != ""].groupby("seen_by"):
            rate = (trained_on.groupby(sample.STRATUM).size() / in_stratum).rename("rate")
            chance[kind] = given.join(rate, on=sample.STRATUM).rate.fillna(0)
            checked = trained_on.sample(min(SEEN_ROWS, len(trained_on)), random_state=train.SEED)
            accuracy[kind] = (np.array(submission.predict(checked.masked_slug)) == checked.label.to_numpy()).mean()
        projected = chance.mul(accuracy.fillna(0)).sum(axis=1) + (1 - chance.sum(axis=1)) * unseen_right
        for outlet, who in (("all", given.label != ""), *((label, given.label == label) for label in sub.LABELS)):
            rows.append((
                checkpoint, f"{by_electra} / {by_ngram}", outlet, who.sum(), given.month[who].notna().mean(),
                *chance[who].mean(), *accuracy, unseen_right[who].mean(), projected[who].mean(),
            ))
    columns = [
        "checkpoint", "aligned_sample_electra_ngram", "outlet", "rows", "listed_share",
        *(f"chance_seen_by_{kind}" for kind in SEEN_BY), *(f"acc_seen_by_{kind}" for kind in SEEN_BY),
        "cv_acc", "projected_test_acc",
    ]
    df = pd.DataFrame(rows, columns=columns)
    df.to_csv(RESULTS / "leaderboard_gap.csv", index=False)
    return df


def cms() -> None:
    df = run_cms_ablation(splits.build_folds(TRAIN_CSV), train.read_vocab("small"))
    print(df.groupby(["regime", "model"], sort=False).acc.mean().unstack().round(4))


def drift() -> None:
    df = run_temporal_drift(pd.read_csv(DATA / "crawl_pool.csv"), train.read_vocab("small"))
    print(df.pivot(index="period", columns="model", values="acc").round(4))


def sections() -> None:
    print(run_section_breakdown().round(4).to_string(index=False))


def paired() -> None:
    print(run_paired_tests().round(4).to_string(index=False))


def gap() -> None:
    print(run_leaderboard_gap().round(4).to_string(index=False))


STEPS = {"cms": cms, "drift": drift, "sections": sections, "paired": paired, "gap": gap}


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m cis_5190_isthatafox.analysis", description=__doc__)
    parser.add_argument("steps", nargs="+", choices=STEPS, help="analyses, run in the order given")
    RESULTS.mkdir(parents=True, exist_ok=True)
    for step in parser.parse_args().steps:
        start = time.perf_counter()
        STEPS[step]()
        print(f"{step}: {time.perf_counter() - start:.0f} s", flush=True)


if __name__ == "__main__":
    main()
