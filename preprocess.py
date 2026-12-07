"""Leaderboard preprocessing, standard library only: one masked slug per CSV row, in order.

`mask_slug` is the rule of `eval_project_b._hide_answers` and is idempotent, so `prepare_data` returns the same
slugs for full training URLs and for the already masked `/some-headline` rows the leaderboard hands over.
"""

import csv
import re
from urllib.parse import unquote, urlparse

_EXTENSION = re.compile(r"\.(html?|shtml|php)$", re.IGNORECASE)


def mask_slug(url_or_path: str) -> str:
    """Last path segment, minus file extension and every word containing a digit."""
    segments = [s for s in urlparse(url_or_path.strip()).path.split("/") if s]
    last = _EXTENSION.sub("", unquote(segments[-1])) if segments else ""
    return "/" + "-".join(w for w in re.split(r"[-_]+", last) if w and not re.search(r"\d", w))


def extract_label(url: str) -> str:
    """`FoxNews`, `NBC`, or `""` when the host is absent, as it is on the leaderboard."""
    host = urlparse(url.strip()).netloc.lower()
    return "FoxNews" if "foxnews" in host else "NBC" if "nbcnews" in host else ""


def prepare_data(csv_path: str) -> tuple[list[str], list[str]]:
    """`(masked slugs, labels)` with one entry per non-empty CSV row, matching `eval_project_b._hide_answers`."""
    with open(csv_path, encoding="utf-8", newline="") as f:
        rows = [row[0] for row in csv.reader(f) if row and row[0].strip()]
    urls = rows[1:] if rows and rows[0].strip().lower() == "url" else rows
    return [mask_slug(url) for url in urls], [extract_label(url) for url in urls]
