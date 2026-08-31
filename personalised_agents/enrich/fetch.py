"""Fetch readable text for the top-scored pages. Only kept-domain URLs ever
reach this module; the CLI enforces that. Failures are logged and skipped;
JS-only/paywalled pages degrade to title+URL records."""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Sequence

from personalised_agents.enrich.scoring import UrlScore


class FetchFailedError(RuntimeError):
    """Raised when the download itself failed (404/DNS/timeout/etc.), as
    distinct from a successful download that yields no extractable text."""


@dataclass(frozen=True)
class PageRecord:
    url: str
    title: str
    domain: str
    text: str | None
    status: str
    fetched_at: str
    visit_count: int
    total_dwell_seconds: int
    score: int
    summary: str | None = None

    @property
    def page_id(self) -> str:
        return hashlib.sha256(self.url.encode("utf-8")).hexdigest()[:16]


def write_page(page: PageRecord, pages_dir: Path) -> Path:
    pages_dir.mkdir(parents=True, exist_ok=True)
    path = pages_dir / f"{page.page_id}.json"
    path.write_text(
        json.dumps(asdict(page), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return path


def fetch_pages(
    scores: Sequence[UrlScore],
    fetch_fn: Callable[[str], str | None],
    *,
    max_pages: int,
    delay_seconds: float,
    pages_dir: str | Path,
    log_path: str | Path,
    now_fn: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
) -> list[PageRecord]:
    pages_dir = Path(pages_dir)
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    pages: list[PageRecord] = []
    for position, item in enumerate(scores[:max_pages]):
        if position and delay_seconds:
            time.sleep(delay_seconds)
        try:
            text = fetch_fn(item.url)
        except Exception as error:  # noqa: BLE001 — any fetch failure is loggable
            with log_path.open("a", encoding="utf-8") as handle:
                handle.write(
                    json.dumps({"url": item.url, "error": str(error)}) + "\n"
                )
            continue
        page = PageRecord(
            url=item.url,
            title=item.title,
            domain=item.domain,
            text=text,
            status="ok" if text else "degraded",
            fetched_at=now_fn().isoformat(),
            visit_count=item.visit_count,
            total_dwell_seconds=item.total_dwell_seconds,
            score=item.score,
        )
        write_page(page, pages_dir)
        pages.append(page)
    return pages


def load_pages(pages_dir: str | Path) -> list[PageRecord]:
    pages_dir = Path(pages_dir)
    pages = []
    for path in sorted(pages_dir.glob("*.json")):
        raw = json.loads(path.read_text(encoding="utf-8"))
        pages.append(PageRecord(**raw))
    pages.sort(key=lambda p: (-p.score, p.url))
    return pages


def default_fetch(url: str) -> str | None:
    """Real network fetch. `fetch_url` returning None means the download
    itself failed (404/DNS/timeout/etc.) — that's a loggable failure, not a
    degrade, so it raises. A successful download that yields no extractable
    text (JS-only/paywalled pages) degrades to None."""
    from trafilatura import extract, fetch_url

    downloaded = fetch_url(url)
    if not downloaded:
        raise FetchFailedError(f"download failed: {url}")
    return extract(downloaded) or None
