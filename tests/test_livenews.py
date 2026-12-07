"""Checks for the Fox live-blog source (`livenews.py`); its place in the pool is checked in `test_data_pipeline.py`."""

import pandas as pd

from cis_5190_isthatafox import livenews, sitemaps


def test_first_seen_folds_url_variants_and_drops_malformed_paths():
    page = "https://www.foxnews.com/live-news/karen-read-retrial-day-7"
    captured = pd.DataFrame(
        [
            (page + "?intcmp=tw_fnc", "20250503120000"),
            (page + ".amp", "20250502090000"),
            (page, "20250601000000"),
            ("https://www.foxnews.com/live-news/feed/content/karen-read.json", "20250101000000"),
            (page + "https:/www.foxnews.com/live-news/karen-read-retrial-day-7", "20250101000000"),
            ("https://www.foxnews.com/live-news/Karen-Read", "20250101000000"),
            ("https://www.foxnews.com/live-news/", "20250101000000"),
        ],
        columns=["original", "timestamp"],
    )
    expected = [{"slug": "karen-read-retrial-day-7", "month": "2025-05"}]
    assert livenews.first_seen(captured).to_dict("records") == expected


def test_catalog_lists_every_live_blog_once_in_the_crawl_catalog_schema():
    catalog = livenews.catalog()  # read from the cached CDX responses in data/livenews/raw
    assert catalog.columns.tolist() == sitemaps.COLUMNS
    assert not catalog.url.duplicated().any() and (catalog.content_type == "liveblog").all()
    assert catalog.url.str.fullmatch(r"https://www\.foxnews\.com/live-news/[a-z0-9-]+").all()
    assert catalog.month.str.fullmatch(r"\d{4}-\d{2}").all() and catalog.month.is_monotonic_increasing
