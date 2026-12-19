"""Read the top-scored pages. Only kept-domain URLs ever reach this module;
the CLI enforces that. Each page is read generically (enrich/content.py) and
checked against the title the browser recorded; a page we cannot read — a
failed download, a wall, nothing beyond the title — is kept as title-only
with the reason, so later steps and the coverage report can see it."""

from __future__ import annotations

import hashlib
import json
import time
from collections import Counter
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Collection, Sequence
from urllib.parse import urljoin

from personalised_agents.capture.store import CapturedPage, clean_url, load_captures
from personalised_agents.enrich.content import check_page, parse_page, titles_agree
from personalised_agents.enrich.scoring import UrlScore
from personalised_agents.enrich.search import is_search_url

# Pages read with an older version are read again. 0 is every record written
# before pages were read this way.
FETCH_VERSION = 1


class FetchFailedError(RuntimeError):
    """Raised when the download itself failed (404/DNS/timeout/etc.), as
    distinct from a successful download that yields no readable content."""


@dataclass(frozen=True)
class Download:
    html: str
    url: str  # where the request ended, after redirects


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
    kind: str = "page"
    metadata: dict[str, Any] = field(default_factory=dict, hash=False)
    canonical_url: str | None = None
    note: str | None = None  # why the page is title-only, or the wall its text was behind
    fetch_version: int = 0

    @property
    def page_id(self) -> str:
        return hashlib.sha256(self.url.encode("utf-8")).hexdigest()[:16]

    @property
    def depth(self) -> str:
        """What could be read: "text", "metadata" (structured data alone) or "title"."""
        if self.status != "ok":
            return "title"
        return "text" if self.text else "metadata"


def title_only(page: PageRecord, note: str) -> PageRecord:
    return replace(
        page, status="degraded", text=None, summary=None, kind="page", metadata={},
        canonical_url=None, note=note,
    )


def write_page(page: PageRecord, pages_dir: Path) -> Path:
    pages_dir.mkdir(parents=True, exist_ok=True)
    path = pages_dir / f"{page.page_id}.json"
    path.write_text(
        json.dumps(asdict(page), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return path


def refreshed(page: PageRecord, item: UrlScore) -> PageRecord:
    """A stored page with this run's title, visits, dwell and score."""
    return replace(
        page, title=item.title, visit_count=item.visit_count,
        total_dwell_seconds=item.total_dwell_seconds, score=item.score,
    )


def read_page(
    item: UrlScore, fetch_fn: Callable[[str], Download], *, now: datetime, log_path: Path,
    previous: PageRecord | None = None,
) -> PageRecord:
    """Download and read one page. When the download fails and an earlier
    read of it had content, that read is kept as it was (an older
    fetch_version, so a later run tries again): a site that now 404s or
    rate-limits must not cost a page its text and summary."""
    page = PageRecord(
        url=item.url, title=item.title, domain=item.domain, text=None, status="ok",
        fetched_at=now.isoformat(), visit_count=item.visit_count,
        total_dwell_seconds=item.total_dwell_seconds, score=item.score,
        fetch_version=FETCH_VERSION,
    )
    try:
        download = fetch_fn(item.url)
    except Exception as error:  # noqa: BLE001 — any fetch failure is loggable
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"url": item.url, "error": str(error)}) + "\n")
        if previous and previous.status == "ok":
            return refreshed(previous, item)
        return title_only(page, f"download failed: {error}")
    content = parse_page(download.html, download.url)
    problem = check_page(content, item.title, item.url)
    if problem:
        return title_only(page, problem)
    return replace(
        page, text=content.text, kind=content.kind, metadata=content.metadata,
        canonical_url=content.canonical_url, note=f"walled: {content.wall}" if content.wall else None,
    )


def capture_to_page(
    item: UrlScore, capture: CapturedPage, *, now: datetime, previous: PageRecord | None = None
) -> PageRecord:
    """Build a PageRecord directly from a local capture (extension or export),
    preserving an existing summary when the captured text has not changed."""
    if (
        previous
        and previous.status == "ok"
        and previous.summary
        and previous.text == capture.text
        and previous.metadata == capture.metadata
    ):
        return refreshed(previous, item)
    return PageRecord(
        url=item.url,
        title=item.title or capture.title,
        domain=item.domain,
        text=capture.text,
        status="ok",
        fetched_at=capture.captured_at or now.isoformat(),
        visit_count=item.visit_count,
        total_dwell_seconds=item.total_dwell_seconds,
        score=item.score,
        summary=None,
        kind=capture.kind,
        metadata=dict(capture.metadata),
        canonical_url=capture.canonical_url,
        note=f"captured: {capture.source}",
        fetch_version=FETCH_VERSION,
    )


def fetch_pages(
    scores: Sequence[UrlScore],
    fetch_fn: Callable[[str], Download],
    *,
    max_pages: int,
    delay_seconds: float,
    pages_dir: str | Path,
    log_path: str | Path,
    now_fn: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
    captures_dir: str | Path | None = None,
    trails_only_domains: Collection[str] = (),
    skip_search_urls: bool = True,
) -> list[PageRecord]:
    """Read the top pages into pages_dir. Local captures (from the Chrome
    extension or official exports) win over HTTP fetches. Search result URLs
    and configured trails-only dashboard domains are skipped during fetching
    (unless locally captured) so they do not consume top_pages slots."""
    pages_dir = Path(pages_dir)
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    stored = {page.url: page for page in load_pages(pages_dir)} if pages_dir.exists() else {}
    captures = load_captures(captures_dir) if captures_dir else {}
    trails_only = {d.lower() for d in trails_only_domains}

    def find_capture(url: str) -> CapturedPage | None:
        if not captures:
            return None
        cap = captures.get(url)
        if cap is not None:
            return cap
        stripped = clean_url(url)
        return captures.get(stripped) if stripped else None

    captured_items: list[UrlScore] = []
    uncaptured_items: list[UrlScore] = []
    for item in scores:
        if skip_search_urls and is_search_url(item.url):
            continue
        has_cap = find_capture(item.url) is not None
        if item.domain.lower() in trails_only and not has_cap:
            continue
        (captured_items if has_cap else uncaptured_items).append(item)

    # Explicitly captured/imported pages from kept domains always make the cut
    # before filling remaining slots with top-scored uncaptured web URLs.
    selected = (captured_items + uncaptured_items)[:max_pages]

    pages: list[PageRecord] = []
    downloads = 0
    for item in selected:
        previous = stored.get(item.url)
        cap = find_capture(item.url)
        if cap is not None:
            page = capture_to_page(item, cap, now=now_fn(), previous=previous)
        elif previous and previous.status == "ok" and previous.fetch_version == FETCH_VERSION:
            page = refreshed(previous, item)
        else:
            if downloads and delay_seconds:
                time.sleep(delay_seconds)
            downloads += 1
            page = read_page(item, fetch_fn, now=now_fn(), log_path=log_path, previous=previous)
        write_page(page, pages_dir)
        pages.append(page)

    merged, absorbed = merge_duplicates(pages, known_urls=stored.keys())
    if absorbed:
        for page in absorbed:
            (pages_dir / f"{page.page_id}.json").unlink(missing_ok=True)
        for page in merged:
            write_page(page, pages_dir)
    return merged


def merge_duplicates(
    pages: Sequence[PageRecord], *, known_urls: Collection[str]
) -> tuple[list[PageRecord], list[PageRecord]]:
    """Fold pages that declare one canonical URL into one page: a readable
    one, then one already in the corpus (its id, and so its side of the
    held-out split, stays put), then the highest-scored. Visits and dwell add
    up. A page whose title disagrees stays apart, so a site that points every
    canonical at its home page does not collapse into one item. Returns the
    pages and the ones folded away."""
    groups: dict[str, list[PageRecord]] = {}
    for page in pages:
        groups.setdefault(page.canonical_url or page.url, []).append(page)

    merged: list[PageRecord] = []
    absorbed: list[PageRecord] = []
    for group in groups.values():
        lead, *rest = sorted(
            group, key=lambda p: (p.status != "ok", p.url not in known_urls, -p.score, p.url)
        )
        same = [p for p in rest if titles_agree(p.title, [lead.title], site=lead.domain)]
        merged.extend(p for p in rest if p not in same)
        if same:
            visits = lead.visit_count + sum(p.visit_count for p in same)
            dwell = lead.total_dwell_seconds + sum(p.total_dwell_seconds for p in same)
            # The score is visits x dwell, as in scoring.score_urls.
            lead = replace(lead, visit_count=visits, total_dwell_seconds=dwell, score=visits * dwell)
        merged.append(lead)
        absorbed.extend(same)
    merged.sort(key=lambda p: (-p.score, p.url))
    return merged, absorbed


def coverage(pages: Sequence[PageRecord]) -> str:
    """What reading got: pages by depth, the kinds of item found, and why and
    where pages stayed title-only."""
    depths = Counter(p.depth for p in pages)
    lines = [
        f"Read {len(pages):,} pages: {depths['text']:,} with text, "
        f"{depths['metadata']:,} from metadata alone, {depths['title']:,} title only."
    ]
    kinds = Counter(p.kind for p in pages if p.kind != "page")
    if kinds:
        lines.append("Kinds: " + _tally(kinds))
    captured = sum(1 for p in pages if p.status == "ok" and (p.note or "").startswith("captured:"))
    if captured:
        lines.append(f"From local captures/imports: {captured:,}")
    walled = sum(1 for p in pages if p.status == "ok" and (p.note or "").startswith("walled:"))
    if walled:
        lines.append(f"Walled, read from metadata alone: {walled:,}")
    thin = [p for p in pages if p.depth == "title"]
    if thin:
        lines.append("Title only, why: " + _tally(Counter((p.note or "unknown").split(":")[0] for p in thin)))
        lines.append("Title only, where: " + _tally(Counter(p.domain for p in thin), limit=10))
    return "\n".join(lines)


def _tally(counts: Counter, limit: int | None = None) -> str:
    return " · ".join(f"{name} {count:,}" for name, count in counts.most_common(limit))


def load_pages(pages_dir: str | Path) -> list[PageRecord]:
    pages_dir = Path(pages_dir)
    pages = []
    for path in sorted(pages_dir.glob("*.json")):
        raw = json.loads(path.read_text(encoding="utf-8"))
        pages.append(PageRecord(**raw))
    pages.sort(key=lambda p: (-p.score, p.url))
    return pages


def default_fetch(url: str) -> Download:
    """Real network fetch: the page's HTML and the URL it ended at. Anything
    but a 200 with a body is a FetchFailedError (404/403/DNS/timeout/etc.)."""
    import trafilatura
    import trafilatura.downloads
    from urllib3.util import Retry

    # trafilatura builds one retry policy for the process, retrying 429s and
    # 5xx with a 15 s backoff: about two minutes per rate-limited page. Give
    # up at once instead; a failed page is tried again on the next run.
    trafilatura.downloads.RETRY_STRATEGY = Retry(
        total=2, redirect=2, connect=0, status_forcelist=(), respect_retry_after_header=False,
    )
    response = trafilatura.fetch_response(url, decode=True)
    if response is None:
        raise FetchFailedError(f"download failed: {url}")
    if response.status != 200 or not response.html:
        raise FetchFailedError(f"HTTP {response.status}: {url}")
    # urllib3 reports a relative redirect target as it was sent.
    return Download(html=response.html, url=urljoin(url, response.url or url))
