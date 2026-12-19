"""Optional local Playwright fallback for pages left title-only after local
captures and plain HTTP fetching (Step 1 of the page-reading ladder).

Playwright is an optional extra (`uv sync --extra browser` + `playwright install chromium`)
and is imported lazily inside the context managers so core runs and tests never
require it. Every rendered page still goes through enrich/content.py's title
and wall check; bot challenges and CAPTCHAs are never bypassed."""

from __future__ import annotations

import time
from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterator, Sequence

from personalised_agents.enrich.content import check_page, parse_page
from personalised_agents.enrich.fetch import (
    FETCH_VERSION,
    Download,
    FetchFailedError,
    PageRecord,
    write_page,
)

BLOCKED_RESOURCE_TYPES = frozenset({"image", "media", "font", "stylesheet"})


class BrowserUnavailableError(RuntimeError):
    """Raised when Playwright is not installed in the current environment."""


def _should_skip_browser_retry(note: str | None, *, signed_in: bool) -> bool:
    """Avoid wasting browser loads on definitively gone pages (410) or
    signed-out-only auth/private misses (401/404) when running signed out."""
    if not note:
        return False
    lowered = note.lower()
    if "http 410" in lowered:
        return True
    if not signed_in and ("http 401" in lowered or "http 404" in lowered):
        return True
    return False


def backfill_title_only_pages(
    pages: Sequence[PageRecord],
    browser_fetch_fn: Callable[[str], Download],
    *,
    pages_dir: str | Path,
    delay_seconds: float = 0.5,
    signed_in: bool = False,
    now_fn: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
) -> tuple[list[PageRecord], int]:
    """Retry ONLY pages that are still title-only using a local browser fetcher.
    Upgraded pages are written immediately for resumability. Returns the updated
    page list and the count of pages upgraded from title-only."""
    pages_dir = Path(pages_dir)
    updated: list[PageRecord] = []
    upgraded = 0
    attempts = 0

    candidates = sum(
        1 for p in pages if p.depth == "title" and not _should_skip_browser_retry(p.note, signed_in=signed_in)
    )

    for page in pages:
        if page.depth != "title" or _should_skip_browser_retry(page.note, signed_in=signed_in):
            updated.append(page)
            continue
        if attempts and delay_seconds:
            time.sleep(delay_seconds)
        attempts += 1
        if attempts % 25 == 0 or attempts == candidates:
            print(f"Browser backfill progress: {attempts}/{candidates} tried, {upgraded} upgraded.", flush=True)
        try:
            download = browser_fetch_fn(page.url)
        except Exception:  # noqa: BLE001 — keep original title-only page on failure
            updated.append(page)
            continue

        content = parse_page(download.html, download.url)
        problem = check_page(content, page.title, page.url)
        if problem:
            updated.append(page)
            continue

        upgraded_page = replace(
            page,
            status="ok",
            text=content.text,
            summary=None,
            kind=content.kind,
            metadata=content.metadata,
            canonical_url=content.canonical_url,
            note=f"walled: {content.wall}" if content.wall else "browser",
            fetched_at=now_fn().isoformat(),
            fetch_version=FETCH_VERSION,
        )
        write_page(upgraded_page, pages_dir)
        updated.append(upgraded_page)
        upgraded += 1

    return updated, upgraded


def _require_playwright():
    try:
        from playwright.sync_api import sync_playwright
    except ImportError as exc:
        raise BrowserUnavailableError(
            "Playwright is not installed. Install it optionally with:\n"
            "  uv sync --extra browser && uv run --extra browser playwright install chromium"
        ) from exc
    return sync_playwright


@contextmanager
def browser_fetcher(
    *,
    profile_dir: Path | None = None,
    timeout_ms: int = 20_000,
) -> Iterator[Callable[[str], Download]]:
    """Open a local Chromium instance (clean signed-out context by default, or
    a dedicated user-managed profile directory) and yield a Download fetcher."""
    sync_playwright = _require_playwright()
    with sync_playwright() as pw:
        browser = None
        if profile_dir is not None:
            context = pw.chromium.launch_persistent_context(
                user_data_dir=str(profile_dir),
                headless=True,
            )
        else:
            browser = pw.chromium.launch(headless=True)
            context = browser.new_context()

        def _route(route) -> None:
            if route.request.resource_type in BLOCKED_RESOURCE_TYPES:
                route.abort()
            else:
                route.continue_()

        context.route("**/*", _route)
        page = context.new_page()

        def fetch(url: str) -> Download:
            response = page.goto(url, wait_until="domcontentloaded", timeout=timeout_ms)
            if response is None:
                raise FetchFailedError(f"browser got no response: {url}")
            if response.status >= 400:
                raise FetchFailedError(f"HTTP {response.status}: {url}")
            # Give client-side JS a brief moment to settle without waiting forever on analytics.
            try:
                page.wait_for_load_state("networkidle", timeout=3_000)
            except Exception:  # noqa: BLE001
                pass
            return Download(html=page.content(), url=page.url)

        try:
            yield fetch
        finally:
            context.close()
            if browser is not None:
                browser.close()


def open_login_browser(profile_dir: Path, start_url: str = "about:blank") -> None:
    """Launch a visible Chromium window backed by a dedicated profile directory
    so the user can manually sign into specific sites they want backfilled."""
    sync_playwright = _require_playwright()
    profile_dir.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as pw:
        context = pw.chromium.launch_persistent_context(
            user_data_dir=str(profile_dir),
            headless=False,
        )
        page = context.pages[0] if context.pages else context.new_page()
        if start_url and start_url != "about:blank":
            page.goto(start_url, wait_until="domcontentloaded")
        print(
            f"Browser open with dedicated profile at {profile_dir}.\n"
            "Sign into the sites you want backfilled, then close the browser window."
        )
        try:
            context.wait_for_event("close", timeout=0)
        except Exception:  # noqa: BLE001
            pass
