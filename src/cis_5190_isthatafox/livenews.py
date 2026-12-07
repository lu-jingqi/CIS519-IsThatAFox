"""Fox `/live-news/` live blogs: the one `url_train` stream that no sitemap lists, read from the Wayback Machine.

Fox's `sitemap.xml?type=liveblogs` is empty, so this stream enters the crawl catalog from the Wayback CDX index
instead. Only the index is requested (a URL and its first capture time per row), never an archived page, and the
raw responses are cached under `data/livenews/raw/`, so a re-run costs no requests. `catalog()` feeds the same
`sitemaps.locate` / `sitemaps.build_pool` / `sample` steps as every sitemap stream.
"""

import gzip
import json
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

import pandas as pd

from .sitemaps import COLUMNS

USER_AGENT = "news-url-research/0.1 (academic coursework; URL index only)"
CDX = "https://web.archive.org/cdx/search/cdx?url=foxnews.com/live-news/&matchType=prefix"
CAPTURES = CDX + "&output=json&fl=original,timestamp&filter=statuscode:200&collapse=urlkey"
RAW = Path("data/livenews/raw")


def _get(url: str) -> bytes:
    """GET that pauses 2 s before every request and backs off on 429/5xx/network errors."""
    request = Request(url, headers={"User-Agent": USER_AGENT})
    for pause in (2, 8, 32, 128):
        time.sleep(pause)
        try:
            with urlopen(request, timeout=300) as response:
                return response.read()
        except HTTPError as error:
            if error.code != 429 and error.code < 500:
                raise
        except OSError:
            pass
    raise ConnectionError(f"giving up on {url}")


def fetch(name: str, url: str) -> bytes:
    """Response body from the `data/livenews/raw` cache, else one polite GET."""
    cache = RAW / f"{name}.gz"
    if not cache.exists():
        RAW.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(gzip.compress(_get(url)))
    return gzip.decompress(cache.read_bytes())


def captures() -> pd.DataFrame:
    """Every captured URL under `foxnews.com/live-news/` with status 200, and when it was first captured."""
    pages = int(fetch("cdx-num-pages", CDX + "&showNumPages=true"))
    bodies = (fetch(f"cdx-page-{page:02d}", f"{CAPTURES}&page={page}") for page in range(pages))
    rows = [row for body in bodies for row in json.loads(body)[1:]]
    return pd.DataFrame(rows, columns=["original", "timestamp"])


def first_seen(captured: pd.DataFrame) -> pd.DataFrame:
    """`slug, month` of every well-formed `/live-news/<slug>` page; `.amp` and tracking-query variants fold into one."""
    path = captured.original.map(lambda url: urlsplit(url).path)
    slug = path.str.extract(r"^/live-news/([a-z0-9-]+)(?:\.amp)?/?$")[0]
    first = captured.timestamp.groupby(slug).min()
    return pd.DataFrame({"slug": first.index, "month": (first.str[:4] + "-" + first.str[4:6]).to_numpy()})


def catalog() -> pd.DataFrame:
    """Live blogs as rows of the crawl catalog; `month` is the first-capture month, a proxy for publication.

    Earliest capture first, so that page is the one `build_pool` keeps for a masked slug that several days share.
    """
    seen = first_seen(captures()).sort_values("month", ignore_index=True)
    urls = "https://www.foxnews.com/live-news/" + seen.slug
    return pd.DataFrame({"url": urls, "content_type": "liveblog", "month": seen.month, "source_sitemap": CDX})[COLUMNS]
