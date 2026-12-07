---
pretty_name: Fox News vs NBC News URL slugs
task_categories: [text-classification]
language: [en]
size_categories: [10K<n<100K]
license: other
configs:
- config_name: default
  data_files: news_source_urls.csv
---

# Fox News vs NBC News URL slugs

Article URLs for binary news-source classification (`FoxNews` vs `NBC`), curated for CIS 4190/5190 Project B by Jingqi Lu, Xinyuan Liang, and Chenfeng Diao.
Code, training scripts, and evaluation results are available at [github.com/lu-jingqi/CIS519-IsThatAFox](https://github.com/lu-jingqi/CIS519-IsThatAFox).

During evaluation, models only receive `masked_slug`: the last URL path segment with any file extension and every word containing a digit stripped.

| origin | split | FoxNews | NBC |
|---|---|---|---|
| `url_train` (course-provided) | `fold0`..`fold4` | 2,372 | 2,428 |
| `sitemap_crawl` (ours) | `train` | 29,021 | 30,000 |
| `wayback_cdx` (ours, Fox live blogs) | `train` | 979 | 0 |

## Schema

Each row contains eight columns: `url`, `masked_slug`, `label`, `section` (first URL path segment), `month` (publication month for NBC, sitemap `<lastmod>` month for Fox articles, first Wayback capture month for Fox live blogs, or empty when unknown), `origin`, `split`, and `subset`.

## Quick start

All 64,800 rows are stored in a single CSV table; use the `split` and `subset` columns to reconstruct the 5-fold benchmark and nested training sizes:

```python
from datasets import load_dataset

df = load_dataset("jingqi-lu/fox-nbc-url-slugs", split="train").to_pandas()
sample_cv = df[df["origin"] == "url_train"]                  # 4,800 rows across fold0..fold4
extra_30k = df[df["subset"].isin(["15k", "30k"])]            # 30,000 aligned crawled URLs
extra_60k = df[df["subset"].isin(["15k", "30k", "60k"])]     # 60,000 aligned crawled URLs
```

## Collection and splits

- **Sources.** Public XML sitemaps of Fox News and NBC News crawled at roughly one request per second while following each site's `robots.txt` rules for generic crawlers. Because Fox's `/live-news/` live blogs are absent from its sitemap, their URLs and first-capture timestamps come from the Wayback Machine CDX index. No article HTML or archived pages were fetched.
- **Distribution alignment.** Section quotas per outlet track `url_train` (Laplace-smoothed, rare sections merged). Within each stream, 85% of sampling weight follows `url_train`'s monthly distribution (2023-01 to 2025-11) and 15% covers 2025-12 to 2026-10 in case the hidden test set includes newer articles.
- **Nested training sets.** `subset` marks the smallest aligned sample containing a crawled row (`15k` and smaller: 15,000 rows, `30k` and smaller: 30,000 rows, `60k` and smaller: 60,000 rows), and is empty for `url_train` rows.
- **Leakage-free folds.** `fold0`..`fold4` partition `url_train` via 5-fold `StratifiedGroupKFold` grouped by `masked_slug` (seed 42). Crawled rows are unique by both `url` and `masked_slug`, with zero `masked_slug` overlap against `url_train`.
- **Raw crawl archive.** `raw/` stores the gzipped sitemap XMLs, the parsed catalog (`raw/sitemap_urls.csv.gz`), and the Wayback CDX index pages (`raw/wayback_cdx/`) from which `news_source_urls.csv` was sampled.
- **Limitations and terms.** `month` is approximate for Fox (`<lastmod>` or first capture). This dataset distributes public URLs and metadata only; headlines and article content remain the property of their respective publishers, and both outlets disallow named AI-training crawlers in `robots.txt`, so check their terms before fetching page text.
