"""Polite XML-sitemap crawler for nbcnews.com and foxnews.com, plus the `url_train` matcher and the pool filter.

Only sitemap XML is ever requested (never article HTML), every URL is checked against the
host's robots.txt, and each host is crawled by one sequential worker at about 1 request/s.
Raw responses are cached under `data/raw/`, so a re-run costs no requests.
"""

import gzip
import re
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen
from urllib.robotparser import RobotFileParser

import numpy as np
import pandas as pd

from .splits import describe

USER_AGENT = "news-sitemap-research/0.1 (academic coursework; XML sitemaps only)"
RAW_DIR = Path("data/raw")
NBC_INDEX = "https://www.nbcnews.com/sitemap/nbcnews/sitemap-index"
NBC_UNDATED = {
    "select": "https://www.nbcnews.com/sitemap/nbcnews/sitemap-select.xml",
    "election": "https://www.nbcnews.com/politics/election-results/sitemap.xml",
}
FOX_SITEMAP = "https://www.foxnews.com/sitemap.xml"
COLUMNS = ["url", "content_type", "month", "source_sitemap"]
POOL_COLUMNS = ["url", "label", "masked_slug", "section", "content_type", "month", "source_sitemap"]
_NS = "{http://www.sitemaps.org/schemas/sitemap/0.9}"
_robots: dict[str, RobotFileParser] = {}


def _get(url: str) -> bytes:
    """GET that pauses 1 s before every request (pacing its host) and backs off on 429/5xx/network errors."""
    request = Request(url, headers={"User-Agent": USER_AGENT, "Accept-Encoding": "gzip"})
    for pause in (1, 4, 16, 64):
        time.sleep(pause)
        try:
            with urlopen(request, timeout=60) as response:
                body = response.read()
                return gzip.decompress(body) if response.headers["Content-Encoding"] == "gzip" else body
        except HTTPError as error:
            if error.code != 429 and error.code < 500:
                raise
        except OSError:
            pass
    raise ConnectionError(f"giving up on {url}")


def _allowed(url: str) -> bool:
    host = urlsplit(url).netloc
    if host not in _robots:
        _robots[host] = RobotFileParser()
        _robots[host].parse(_get(f"https://{host}/robots.txt").decode().splitlines())
    return _robots[host].can_fetch(USER_AGENT, url)


def fetch(url: str) -> bytes:
    """Sitemap body from the `data/raw` cache, else one robots-checked polite GET."""
    cache = RAW_DIR / urlsplit(url).netloc / (re.sub(r"\W+", "-", url.split("/", 3)[3]) + ".gz")
    if not cache.exists():
        if not _allowed(url):
            raise PermissionError(f"robots.txt disallows {url}")
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(gzip.compress(_get(url)))
    return gzip.decompress(cache.read_bytes())


def parse(xml: bytes) -> list[tuple[str, str]]:
    """`(loc, lastmod)` of every entry in a `<urlset>` or `<sitemapindex>`."""
    return [(node.findtext(_NS + "loc"), node.findtext(_NS + "lastmod", "")) for node in ET.fromstring(xml)]


def rcna_month(urls: pd.Series, dated: pd.DataFrame) -> pd.Series:
    """Publication month interpolated from NBC's monotonically increasing `rcna` article ids (NaN without one)."""
    ids = dated.url.str.extract(r"-rcna(\d+)$")[0].astype(float)
    knots = ids.groupby(dated.month).median().dropna().cummax().drop_duplicates()
    query = urls.str.extract(r"-rcna(\d+)$")[0].astype(float)
    position = np.interp(query.fillna(0), knots.values, np.arange(len(knots))).round().astype(int)
    return pd.Series(knots.index[position], index=urls.index).where(query.notna())


def crawl_nbc() -> pd.DataFrame:
    """Every monthly article/video/slideshow sitemap (month = publication month) plus the two undated streams."""
    rows = []
    for sitemap, _ in parse(fetch(NBC_INDEX)):
        if dated := re.search(r"sitemap-(\d{4}-\d{2})-(article|video|slideshow)\.xml$", sitemap):
            month, kind = dated.groups()
            rows += [(url, kind, month, sitemap) for url, _ in parse(fetch(sitemap))]
    dated = pd.DataFrame(rows, columns=COLUMNS)
    rows = []
    for kind, sitemap in NBC_UNDATED.items():
        rows += [(url, kind, lastmod[:7], sitemap) for url, lastmod in parse(fetch(sitemap))]
    undated = pd.DataFrame(rows, columns=COLUMNS)
    undated["month"] = rcna_month(undated.url, dated).fillna(undated.month)  # publication month beats <lastmod>
    return pd.concat([dated, undated])


def crawl_fox(since: str) -> pd.DataFrame:
    """Article pages hold 5,000 URLs each, newest `<lastmod>` first, so bisect for the page that reaches `since`."""

    def page(n: int, kind: str = "articles") -> list[tuple[str, str, str, str]]:
        sitemap = f"{FOX_SITEMAP}?type={kind}" + (f"&page={n}" if n > 1 else "")
        return [(url, kind.rstrip("s"), lastmod[:7], sitemap) for url, lastmod in parse(fetch(sitemap))]

    index = "".join(sitemap for sitemap, _ in parse(fetch(FOX_SITEMAP)))
    low, high = 1, max(map(int, re.findall(r"type=articles&page=(\d+)", index)))
    while low < high:  # find the first page whose oldest entry predates `since`
        middle = (low + high) // 2
        rows = page(middle)
        low, high = (middle + 1, high) if rows and rows[-1][2] >= since else (low, middle)
    rows = [row for n in range(1, low + 1) for row in page(n)] + page(1, "liveblogs")
    return pd.DataFrame(rows, columns=COLUMNS)


def crawl(fox_since: str) -> pd.DataFrame:
    """Both outlets at once, one sequential worker (one request stream) per host. First sighting of a URL wins."""
    with ThreadPoolExecutor(2) as hosts:
        nbc, fox = hosts.submit(crawl_nbc), hosts.submit(crawl_fox, fox_since)
        return pd.concat([nbc.result(), fox.result()]).drop_duplicates("url", ignore_index=True)


def locate(folds: pd.DataFrame, catalog: pd.DataFrame) -> pd.DataFrame:
    """`url_train` rows joined to their catalog entry: adds `content_type`, `month` and `month_source`.

    `month_source` is `sitemap` or `wayback` for an exact URL match (whichever source listed the URL), `rcna` when
    only the article id could be interpolated, else `unmatched`. A Fox `/live-news/` URL is a live blog by its
    path alone, so it joins that stream even when the Wayback index has never captured it.
    """
    dated = catalog[catalog.source_sitemap.str.contains(r"nbcnews/sitemap-\d")]
    located = folds.join(catalog.set_index("url")[["content_type", "month", "source_sitemap"]], on="url")
    estimate = rcna_month(folds.url, dated)
    archived = located.source_sitemap.str.contains("web.archive.org", na=False, regex=False)
    listed = np.where(archived, "wayback", "sitemap")
    source = np.select([located.month.notna(), estimate.notna()], [listed, "rcna"], "unmatched")
    live_blog = (folds.label == "FoxNews") & (folds.section == "live-news")
    return located.drop(columns="source_sitemap").assign(
        content_type=located.content_type.mask(live_blog, "liveblog"),
        month=located.month.fillna(estimate),
        month_source=source,
    )


def build_pool(catalog: pd.DataFrame, located: pd.DataFrame, since: str, until: str) -> pd.DataFrame:
    """Clean candidates: page forms and eras `url_train` covers, one row per masked slug, none shared with it.

    `catalog` holds every source: the sitemap crawl and the Wayback live blogs (`livenews.catalog`). Each
    (label, content_type) stream is kept from `since` to `until`. A stream that `url_train` samples earlier than
    `since` (slideshows, select, live blogs) opens at the 1st-percentile month of its `url_train` rows instead.
    """
    stream = ["label", "content_type"]
    months = located.dropna(subset="content_type").sort_values("month").groupby(stream).month
    opens = months.agg(lambda m: m.iloc[len(m) // 100]).clip(upper=since).rename("opens")
    pool = describe(catalog.url).join(catalog[COLUMNS[1:]]).join(opens, on=stream)
    seen_sections = pd.MultiIndex.from_frame(located[["label", "section"]])
    keep = (
        (pool.masked_slug != "/")
        & pool.month.between(pool.opens, until)
        & pd.MultiIndex.from_frame(pool[["label", "section"]]).isin(seen_sections)
        & ~pool.masked_slug.isin(located.masked_slug)
    )
    return pool[keep].drop_duplicates("masked_slug")[POOL_COLUMNS]
