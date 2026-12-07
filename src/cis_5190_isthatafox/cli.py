"""Data pipeline. Run from the repository root: `cis-5190-isthatafox folds crawl pool sample cv`.

`folds` and `crawl` write the inputs every round shares; `pool`, `sample` and `cv` write this round's folders
(`data/v2/`, `results/v2/`, `runs/v2/`: see `paths.py`).
"""

import argparse
import json
import time

import pandas as pd

from . import benchmark, livenews, sample, sitemaps, splits
from .paths import DATA, FOLDS_CSV, RESULTS, RUNS, TRAIN_CSV

CATALOG_CSV = sitemaps.RAW_DIR / "sitemap_urls.csv.gz"
SINCE = "2023-01"  # first month of `url_train`'s main window (measured: see dataset_summary.json)
UNTIL = "2026-10"  # course release month: the hidden test set cannot contain anything newer
SEED = 42
SIZES = (15_000, 30_000, 60_000)  # nested aligned samples
VARIANTS = ("aligned_15k", "aligned_30k", "aligned_60k", "unaligned_30k")


def folds() -> None:
    FOLDS_CSV.parent.mkdir(exist_ok=True)
    splits.build_folds(TRAIN_CSV).to_csv(FOLDS_CSV, index=False)


def crawl() -> None:
    sitemaps.crawl(SINCE).to_csv(CATALOG_CSV, index=False)
    print(f"{len(livenews.captures())} Wayback captures cached in {livenews.RAW}")


def pool() -> None:
    """Both sources in one catalog (the first sighting of a URL wins), then the same matcher and filter for all."""
    catalog = pd.concat([pd.read_csv(CATALOG_CSV), livenews.catalog()]).drop_duplicates("url", ignore_index=True)
    located = sitemaps.locate(pd.read_csv(FOLDS_CSV), catalog)
    DATA.mkdir(parents=True, exist_ok=True)
    located.to_csv(DATA / "url_train_months.csv", index=False)
    sitemaps.build_pool(catalog, located, SINCE, UNTIL).to_csv(DATA / "crawl_pool.csv", index=False)


def draw() -> None:
    train, candidates = pd.read_csv(DATA / "url_train_months.csv"), pd.read_csv(DATA / "crawl_pool.csv")
    train_months = sample.month_dist(train)
    main = sample.main_window(train_months)
    hedge = (str(pd.Period(main[1]) + 1), UNTIL)
    train["group"], candidates["group"] = sample.section_group(train, train), sample.section_group(candidates, train)
    candidates["weight"] = sample.time_weight(candidates, train, hedge[0])
    aligned = sample.sample_aligned(candidates, train, SIZES, SEED)
    nested = {f"{n // 1000}k": rows for n, rows in aligned.items()}
    sets = {f"train_aligned_{name}": rows for name, rows in nested.items()}
    sets["train_unaligned_30k"] = sample.sample_unaligned(candidates, 30_000, SEED)
    for name, rows in sets.items():
        rows[sitemaps.POOL_COLUMNS].to_csv(DATA / f"{name}.csv", index=False)

    hf_dir = DATA / "hf_dataset"
    hf_dir.mkdir(exist_ok=True)
    table = sample.hf_table(train, nested)
    table.to_csv(hf_dir / "news_source_urls.csv", index=False)
    (hf_dir / "README.md").write_text(sample.dataset_card(table, main, hedge))

    def by_label(counts: pd.Series) -> dict:
        return {label: counts[label].to_dict() for label in sample.LABELS}

    def streams(rows: pd.DataFrame) -> dict:
        return by_label(rows.groupby("label").content_type.value_counts())

    compared = {"crawl_pool": candidates, **sets}
    summary = {
        "url_train": {
            "rows": len(train),
            "month_source": by_label(train.groupby("label").month_source.value_counts()),
            "streams": streams(train),
            "main_window": main,
            "hedge_window": hedge,
            "months_with_1pct_or_more": by_label(train_months[train_months >= sample.MAIN_MONTH_SHARE].round(4)),
        },
        "streams": {name: streams(rows) for name, rows in compared.items()},
        "tvd_to_url_train": {name: sample.tvd(rows, train) for name, rows in compared.items()},
    }
    (DATA / "dataset_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    RESULTS.mkdir(parents=True, exist_ok=True)
    sample.composition({"url_train": train, **compared}).to_csv(RESULTS / "dataset_composition.csv")
    sample.alignment(compared, train, hedge[0]).to_csv(RESULTS / "dataset_alignment.csv", index=False)


def cv() -> None:
    """Official baseline and TF-IDF + LR on the golden folds, alone and with each crawled sample."""
    golden = pd.read_csv(FOLDS_CSV)
    crawled = {f"+{name}": pd.read_csv(DATA / f"train_{name}.csv") for name in VARIANTS}
    RUNS.mkdir(parents=True, exist_ok=True)
    for variant, extra in ({"url_train_4.8k": golden.iloc[:0]} | crawled).items():
        oof = benchmark.cross_validate(golden, extra)
        oof.to_csv(RUNS / f"oof_{variant}_baselines.csv", index=False)
        metrics = benchmark.score(oof, variant)
        benchmark.upsert(metrics, RESULTS / "metrics.csv")
        print(metrics.groupby(["data_variant", "model"], sort=False).acc.agg(["mean", "std"]).round(4), flush=True)


STEPS = {"folds": folds, "crawl": crawl, "pool": pool, "sample": draw, "cv": cv}


def main() -> None:
    parser = argparse.ArgumentParser(prog="cis-5190-isthatafox", description=__doc__)
    parser.add_argument("steps", nargs="+", choices=STEPS, help="pipeline steps, run in the order given")
    for step in parser.parse_args().steps:
        start = time.perf_counter()
        STEPS[step]()
        print(f"{step}: {time.perf_counter() - start:.0f} s", flush=True)
