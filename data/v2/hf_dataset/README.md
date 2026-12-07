---
pretty_name: Fox News vs NBC News URL slugs
task_categories: [text-classification]
language: [en]
size_categories: [10K<n<100K]
configs:
- config_name: default
  data_files: news_source_urls.csv
---

# Fox News vs NBC News URL slugs

Article URLs for binary news-source classification (`FoxNews` vs `NBC`), built for CIS 5190 Project B.
A model only ever sees `masked_slug`: the last path segment without file extension or any word containing a digit.

| origin | split | FoxNews | NBC |
|---|---|---|---|
| `url_train` (course-provided) | `fold0`..`fold4` | 2,372 | 2,428 |
| `sitemap_crawl` (ours) | `train` | 29,021 | 30,000 |
| `wayback_cdx` (ours, Fox live blogs) | `train` | 979 | 0 |

Columns: `url`, `masked_slug`, `label`, `section` (first path segment), `month` (publication month for NBC,
sitemap `<lastmod>` month for Fox articles, first Wayback capture month for Fox live blogs, empty when unknown),
`origin`, `split`, `subset`.

- **Source.** The publishers' public XML sitemaps, at about one request per second and within each site's
  robots.txt rules for generic crawlers. Fox's `/live-news/` live blogs are in no sitemap, so their URLs come
  from the Wayback Machine's CDX index (URL and first capture time only). No article or archived page was fetched.
- **Aligned to `url_train`.** Section quotas per outlet follow `url_train` (Laplace-smoothed, rare sections
  merged). 85% of the sampling weight follows `url_train`'s month distribution per source stream (main window
  2023-01 to 2025-11); 15% is a hedge on 2025-12 to 2026-10 in case the hidden test set is more recent.
- **Nested sizes.** `subset` names the smallest aligned sample that contains a crawled row (`15k` and smaller: 15,000 rows, `30k` and smaller: 30,000 rows, `60k` and smaller: 60,000 rows),
  so one file holds every training-set size we evaluated; it is empty for `url_train` rows.
- **Splits.** `fold0`..`fold4` are five folds of `url_train`, stratified by label and grouped by `masked_slug`
  (`StratifiedGroupKFold`, seed 42). Crawled rows are unique by URL and by `masked_slug`, and none shares a
  `masked_slug` with a `url_train` row, so they can join any training fold.
- **Raw files.** `raw/` holds the crawl as it was saved: the gzipped sitemap XML of both sites, the catalog parsed
  from it (`raw/sitemap_urls.csv.gz`, one row per listed URL with its content type, month and source sitemap) and
  the Wayback CDX index pages for Fox's live blogs (`raw/wayback_cdx/`). `news_source_urls.csv` is sampled from them.
- **Limitations.** `month` is approximate for Fox. This is a list of URLs: headlines and articles belong to
  their publishers, and both sites' robots.txt disallow named AI-training crawlers, so check their terms
  before fetching page content.
