"""
Build a knowledge graph of the current news landscape from recent headlines.

1) Load the last LOOKBACK_DAYS of data/articles_<date>.csv.
2) Preprocess: dedupe titles, strip source cruft, drop noise (insider trades,
   earnings-call transcripts, analyst-rating boilerplate), cap headline count.
3) Extract a KG with kg-gen (LLM extraction + entity/relation clustering).
4) Aggregate relations into a weighted graph, detect communities, rank salient
   nodes, export structured JSON, and render a PNG via networkx + matplotlib.

Designed to be called by send_off_email. `build_news_kg()` returns a Path to the
PNG or None (e.g. no data / no API key / empty graph), mirroring the
build_summary_tsne_chart() contract.
"""

import re
from datetime import datetime
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()
DATA_DIR = Path("data")
# Trailing "source" cruft appended to headlines by aggregators, e.g. " - Reuters", " | CNBC".
SOURCE_SUFFIX = re.compile(r"\s*[-\u2013\u2014|]\s*[A-Z][A-Za-z0-9.&' ]{1,30}$")


def _discover_article_files() -> list[tuple[datetime, Path]]:
    """Return sorted (date, path) for data/articles_YYYY-MM-DD.csv (dated files only)."""
    pattern = re.compile(r"articles_(\d{4}-\d{2}-\d{2})\.csv$")
    out: list[tuple[datetime, Path]] = []
    if not DATA_DIR.exists():
        return out
    for p in DATA_DIR.iterdir():
        if not p.is_file():
            continue
        m = pattern.match(p.name)
        if not m:
            continue
        try:
            d = datetime.strptime(m.group(1), "%Y-%m-%d")
        except ValueError:
            continue
        out.append((d, p))
    out.sort(key=lambda x: x[0])
    return out


def _clean_title(title: str) -> str:
    """Normalize a headline: collapse whitespace, strip trailing source name."""
    t = re.sub(r"\s+", " ", str(title)).strip()
    t = SOURCE_SUFFIX.sub("", t).strip()
    return t
