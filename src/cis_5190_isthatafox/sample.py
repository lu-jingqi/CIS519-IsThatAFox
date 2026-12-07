"""Two-step decoupled sampler that aligns crawled rows to `url_train`, plus the Hugging Face export.

Step 1 (time): every pool row gets a weight such that 85% of an outlet's mass follows `url_train`'s
month distribution and 15% is a temporal hedge spread over the months after `url_train` ends.
Step 2 (section): Laplace-smoothed section quotas per outlet are filled without replacement, split over
months by those weights; a stratum that runs short hands its leftover quota to the others. Classes stay 50/50.
Sizes are nested: every pool row has one seeded priority and each size keeps the top rows of every stratum.
"""

from pathlib import Path

import numpy as np
import pandas as pd

LABELS = ["FoxNews", "NBC"]
HEDGE = 0.15
MIN_SECTION_ROWS = 15
MAIN_MONTH_SHARE = 0.01
STREAM = ["label", "content_type"]
CELL = [*STREAM, "month"]
STRATUM = ["label", "group", "content_type", "month"]
ALIGNED = ("section", "month", "content_type")
HF_COLUMNS = ["url", "masked_slug", "label", "section", "month", "origin", "split", "subset"]


def month_dist(frame: pd.DataFrame) -> pd.Series:
    """P(month | label) over the rows whose month is known, indexed by (label, month)."""
    return frame.dropna(subset="month").groupby("label").month.value_counts(normalize=True).sort_index()


def main_window(train_months: pd.Series) -> tuple[str, str]:
    """First and last month that hold at least 1% of an outlet's located `url_train` rows."""
    months = train_months[train_months >= MAIN_MONTH_SHARE].index.get_level_values("month")
    return months.min(), months.max()


def section_group(frame: pd.DataFrame, train: pd.DataFrame) -> pd.Series:
    """`section`, with sections that have fewer than 15 `url_train` rows for their outlet merged into `other`."""
    counts = train.groupby(["label", "section"]).size()
    common = counts[counts >= MIN_SECTION_ROWS].index
    return frame.section.where(pd.MultiIndex.from_frame(frame[["label", "section"]]).isin(common), "other")


def time_weight(pool: pd.DataFrame, train: pd.DataFrame, hedge_from: str) -> pd.Series:
    """Step 1. Each outlet's target mass per (stream, month) cell, spread evenly over that cell's pool rows.

    Months are matched per source stream because `url_train` was evidently drawn stream by stream (NBC articles
    from 5 months, NBC videos from 12, slideshows and select from their whole archive). The tiny floor lets a
    section fall back on its other months once every weighted month is used up.
    """
    located = train.dropna(subset=CELL)
    per_label = located.groupby("label").size()

    def share(keys: list[str]) -> pd.Series:  # P(keys | label) in url_train, looked up for every pool row
        train_share = located.groupby(keys).size().div(per_label, level="label").rename("share")
        return pool.join(train_share, on=keys).share.fillna(0)

    hedge = pool.month >= hedge_from
    hedge_rows = hedge.groupby([pool.label, pool.content_type]).transform("sum").clip(lower=1)
    main = share(CELL) / pool.groupby(CELL).url.transform("size")
    return (1 - HEDGE) * main + HEDGE * share(STREAM) * hedge / hedge_rows + 1e-12


def allocate(shares: pd.Series, available: pd.Series, total: int) -> pd.Series:
    """Integer quotas proportional to `shares`; a stratum capped by `available` passes its shortfall to the rest."""
    quota, free = pd.Series(0.0, index=shares.index), pd.Series(True, index=shares.index)
    while True:
        quota[free] = shares[free] / shares[free].sum() * (total - quota[~free].sum())
        capped = free & (quota > available)
        if not capped.any():
            break
        quota[capped], free[capped] = available[capped], False
    whole = np.floor(quota).astype(int)
    whole.loc[(quota - whole).nlargest(total - whole.sum()).index] += 1
    return whole


def quotas(pool: pd.DataFrame, train: pd.DataFrame, n: int) -> pd.Series:
    """Step 2. Rows to draw from every (outlet, section group, stream, month) stratum for a sample of `n`.

    `pool` and `train` carry a `group` column (see `section_group`); `pool` also a `weight` column. `allocate`
    runs twice: section quotas within an outlet, then (stream, month) quotas within a section, so nothing is
    ever drawn with replacement at either level.
    """
    per_label = min(n // 2, pool.label.value_counts().min())
    parts = []
    for label in LABELS:
        candidates = pool[pool.label == label]
        shares = train[train.label == label].group.value_counts() + 1
        available = candidates.group.value_counts().reindex(shares.index, fill_value=0)
        for group, quota in allocate(shares, available, per_label).items():
            cells = candidates[candidates.group == group].groupby(STRATUM)
            parts.append(allocate(cells.weight.sum(), cells.size(), quota))
    return pd.concat(parts).rename("quota")


def sample_aligned(
    pool: pd.DataFrame, train: pd.DataFrame, sizes: tuple[int, ...], seed: int
) -> dict[int, pd.DataFrame]:
    """One aligned sample per size, each exactly on its own quotas.

    Every pool row draws one priority and a size keeps the first `quota` rows of each stratum, so a smaller
    sample is contained in a larger one wherever no stratum quota shrinks as the size grows.
    """
    priority = pd.Series(np.random.default_rng(seed).random(len(pool)), index=pool.index)
    rank = priority.groupby([pool[key] for key in STRATUM]).rank(method="first")
    samples = {}
    for n in sizes:
        quota = pool.join(quotas(pool, train, n), on=STRATUM).quota
        samples[n] = pool[rank <= quota].sample(frac=1, random_state=seed).reset_index(drop=True)
    return samples


def sample_unaligned(pool: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Class-balanced uniform draw: the "blind crawl" baseline for the Datasets ablation."""
    balanced = pool.groupby("label").sample(n // 2, random_state=seed)
    return balanced.sample(frac=1, random_state=seed).reset_index(drop=True)


def tvd(sample: pd.DataFrame, train: pd.DataFrame) -> dict:
    """Total variation distance to `url_train` of the section, month and stream distributions, per outlet."""

    def distance(column: str, label: str) -> float:
        p, q = (frame[frame.label == label][column].value_counts(normalize=True) for frame in (sample, train))
        return round(float(p.sub(q, fill_value=0).abs().sum() / 2), 4)

    return {label: {column: distance(column, label) for column in ALIGNED} for label in LABELS}


def composition(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Rows per (outlet, stream) in each frame; `url_train` rows that no source lists form the stream `unlisted`."""
    unlisted = {"content_type": "unlisted"}
    streams = {name: frame.fillna(unlisted).groupby(STREAM).size() for name, frame in frames.items()}
    return pd.DataFrame(streams).fillna(0).astype(int)


def alignment(frames: dict[str, pd.DataFrame], train: pd.DataFrame, hedge_from: str) -> pd.DataFrame:
    """One row per (frame, outlet): the three TVDs to `url_train` and the share of dated rows in the hedge window."""
    rows = []
    for name, frame in frames.items():
        for label, distances in tvd(frame, train).items():
            months = frame[frame.label == label].month.dropna()
            rows.append((name, label, len(months), *distances.values(), round(float((months >= hedge_from).mean()), 4)))
    columns = ["dataset", "label", "dated_rows", *(f"tvd_{column}" for column in ALIGNED), "hedge_share"]
    return pd.DataFrame(rows, columns=columns)


def hf_table(train: pd.DataFrame, nested: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """`url_train` (split `fold0`..`fold4`) stacked on the largest aligned crawl sample (split `train`).

    `nested` maps a size name to its sample, smallest first; `subset` is the smallest one that holds the row.
    """
    given = train.assign(origin="url_train", split="fold" + train.fold.astype(str), subset="")
    crawl = list(nested.values())[-1].assign(split="train", subset="")
    crawl["origin"] = np.where(crawl.content_type == "liveblog", "wayback_cdx", "sitemap_crawl")
    for name, rows in reversed(nested.items()):
        crawl.loc[crawl.url.isin(rows.url), "subset"] = name
    return pd.concat([given, crawl])[HF_COLUMNS]


def dataset_card(table: pd.DataFrame, main: tuple[str, str], hedge: tuple[str, str]) -> str:
    """README.md for the Hugging Face Hub, filled in from the `dataset_card.md` template next to this module."""
    rows = table.groupby(["origin", "label"]).size()
    sizes = table[table.origin != "url_train"].subset.value_counts().sort_index().cumsum()
    nested = ", ".join(f"`{name}` and smaller: {size:,} rows" for name, size in sizes.items())
    template = Path(__file__).with_name("dataset_card.md").read_text()
    return template.format(
        given=rows["url_train"], crawl=rows["sitemap_crawl"], wayback=rows["wayback_cdx"], nested=nested,
        main=main, hedge=hedge,
    )
