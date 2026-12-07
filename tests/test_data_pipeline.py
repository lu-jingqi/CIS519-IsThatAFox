import os
from urllib.parse import urlparse

import pandas as pd
import pytest

from cis_5190_isthatafox import splits
from cis_5190_isthatafox.mask import extract_label, mask_slug
from cis_5190_isthatafox.paths import DATA, FOLDS_CSV
from eval_project_b import _hide_answers

NESTED = {"train_aligned_15k": 15_000, "train_aligned_30k": 30_000, "train_aligned_60k": 60_000}
SAMPLE_SIZES = NESTED | {"train_unaligned_30k": 30_000}
POOL_SCHEMA = ["url", "label", "masked_slug", "section", "content_type", "month", "source_sitemap"]


def read(name: str) -> pd.DataFrame:
    return pd.read_csv(DATA / f"{name}.csv", keep_default_na=False)


@pytest.fixture(scope="module")
def folds() -> pd.DataFrame:
    return pd.read_csv(FOLDS_CSV, keep_default_na=False)


def test_mask_slug_matches_the_evaluator_and_is_idempotent():
    labels, hidden_csv = _hide_answers("url_train.csv")
    hidden = pd.read_csv(hidden_csv).url
    os.remove(hidden_csv)
    urls = pd.read_csv("url_train.csv").url

    assert len(urls) == 4800
    assert urls.map(mask_slug).tolist() == hidden.tolist()
    assert urls.map(extract_label).tolist() == labels
    assert hidden.map(mask_slug).tolist() == hidden.tolist()
    assert urls.map(lambda url: mask_slug(urlparse(url).path)).tolist() == hidden.tolist()
    assert mask_slug("/politics/some-headline") == mask_slug("/some-headline") == "/some-headline"


def test_folds_share_no_masked_slug(folds):
    assert folds.columns.tolist() == ["url", "label", "masked_slug", "section", "fold"]
    assert sorted(folds.fold.unique()) == [0, 1, 2, 3, 4]
    assert folds.groupby("masked_slug").fold.nunique().max() == 1


def test_golden_folds_file_is_the_split_every_round_rebuilds(folds):
    assert splits.build_folds("url_train.csv").equals(folds)


@pytest.mark.parametrize("name", ["crawl_pool", *SAMPLE_SIZES])
def test_crawled_rows_never_leak_into_validation(folds, name):
    crawled = read(name)
    assert crawled.columns.tolist() == POOL_SCHEMA
    assert not crawled.masked_slug.isin(folds.masked_slug).any()
    assert not crawled.url.duplicated().any() and not crawled.masked_slug.duplicated().any()
    assert (crawled.masked_slug == crawled.url.map(mask_slug)).all() and (crawled.masked_slug != "/").all()


@pytest.mark.parametrize("name,size", SAMPLE_SIZES.items())
def test_samples_are_exactly_class_balanced(name, size):
    sample = read(name)
    assert sample.label.value_counts().to_dict() == {"FoxNews": size // 2, "NBC": size // 2}
    assert sample.label.head(50).nunique() == 2
    assert sample.url.isin(read("crawl_pool").url).all()


def test_aligned_samples_are_nested():
    small, medium, large = (set(read(name).url) for name in NESTED)
    assert small < medium < large


def test_live_blogs_are_one_fox_stream_of_the_pool(folds):
    pool, located = read("crawl_pool"), read("url_train_months")
    live = pool[pool.content_type == "liveblog"]
    assert len(live) > 900 and (live.label == "FoxNews").all() and (live.section == "live-news").all()
    assert (pool.content_type == "liveblog").equals(pool.url.str.contains("foxnews.com/live-news/", regex=False))
    assert live.month.between("2021-07", "2026-10").all()  # the stream's window, like every other stream's

    given = located[located.section == "live-news"]
    assert len(given) == 122 and (given.content_type == "liveblog").all()
    assert given.month_source.value_counts().to_dict() == {"wayback": 120, "unmatched": 2}
    assert located.drop(columns=["content_type", "month", "month_source"]).equals(folds)
    for name, size in NESTED.items():  # the section's quota is filled until the stream runs out
        taken = (read(name).section == "live-news").sum()
        assert taken == len(live) or taken / (size // 2) == pytest.approx(len(given) / 2372, abs=1e-3)
