"""Canonical slug masking: the only view of a URL the leaderboard model ever sees.

`mask_slug` reproduces `eval_project_b._hide_answers` row for row and is idempotent,
so it works on full URLs, on `/section/some-headline` and on already masked `/some-headline`.
"""

import re
from urllib.parse import unquote, urlparse

_EXTENSION = re.compile(r"\.(html?|shtml|php)$", re.IGNORECASE)


def _segments(url_or_path: str) -> list[str]:
    return [s for s in urlparse(url_or_path.strip()).path.split("/") if s]


def mask_slug(url_or_path: str) -> str:
    """Last path segment, minus file extension and every word containing a digit."""
    segments = _segments(url_or_path)
    last = _EXTENSION.sub("", unquote(segments[-1])) if segments else ""
    return "/" + "-".join(w for w in re.split(r"[-_]+", last) if w and not re.search(r"\d", w))


def extract_label(url: str) -> str:
    """`FoxNews`, `NBC`, or `""` for any other host."""
    host = urlparse(url.strip()).netloc.lower()
    return "FoxNews" if "foxnews" in host else "NBC" if "nbcnews" in host else ""


def extract_section(url: str) -> str:
    """First path segment when the path has more than one, else `""`."""
    segments = _segments(url)
    return segments[0] if len(segments) > 1 else ""
