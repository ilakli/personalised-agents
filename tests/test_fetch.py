import json
from datetime import datetime, timezone

import trafilatura

from personalised_agents.enrich.fetch import (
    FetchFailedError,
    PageRecord,
    default_fetch,
    fetch_pages,
    load_pages,
)
from personalised_agents.enrich.scoring import UrlScore

NOW = datetime(2026, 8, 31, tzinfo=timezone.utc)


def score(url: str, s: int = 100) -> UrlScore:
    return UrlScore(
        url=url, title="T", domain="docs.example.com",
        visit_count=2, total_dwell_seconds=50, score=s,
    )


def run(tmp_path, scores, fetch_fn, max_pages=10):
    return fetch_pages(
        scores, fetch_fn,
        max_pages=max_pages, delay_seconds=0,
        pages_dir=tmp_path / "pages", log_path=tmp_path / "fetch_log.jsonl",
        now_fn=lambda: NOW,
    )


def test_fetched_text_is_stored(tmp_path):
    pages = run(tmp_path, [score("https://docs.example.com/a")], lambda url: "body text")
    assert pages[0].status == "ok"
    assert pages[0].text == "body text"
    assert (tmp_path / "pages" / f"{pages[0].page_id}.json").exists()


def test_none_degrades_to_title_and_url(tmp_path):
    pages = run(tmp_path, [score("https://docs.example.com/a")], lambda url: None)
    assert pages[0].status == "degraded"
    assert pages[0].text is None


def test_exceptions_are_logged_and_skipped(tmp_path):
    def boom(url):
        raise OSError("connection refused")

    pages = run(tmp_path, [score("https://docs.example.com/a")], boom)
    assert pages == []
    log = [json.loads(l) for l in (tmp_path / "fetch_log.jsonl").read_text().splitlines()]
    assert log[0]["url"] == "https://docs.example.com/a"
    assert "connection refused" in log[0]["error"]


def test_max_pages_limits_fetching(tmp_path):
    calls = []
    scores = [score(f"https://docs.example.com/{i}", s=100 - i) for i in range(5)]
    run(tmp_path, scores, lambda url: calls.append(url) or "x", max_pages=2)
    assert len(calls) == 2


def test_load_pages_roundtrips_sorted(tmp_path):
    run(
        tmp_path,
        [score("https://docs.example.com/low", 10), score("https://docs.example.com/high", 90)],
        lambda url: "x",
    )
    loaded = load_pages(tmp_path / "pages")
    assert [p.score for p in loaded] == [90, 10]
    assert isinstance(loaded[0], PageRecord)


def test_page_id_is_stable_hex(tmp_path):
    [page] = run(tmp_path, [score("https://docs.example.com/a")], lambda url: "x")
    assert len(page.page_id) == 16
    int(page.page_id, 16)


def test_default_fetch_raises_when_download_fails(monkeypatch):
    monkeypatch.setattr(trafilatura, "fetch_url", lambda url: None)
    try:
        default_fetch("https://docs.example.com/missing")
        assert False, "expected FetchFailedError"
    except FetchFailedError:
        pass


def test_default_fetch_returns_none_when_extract_fails(monkeypatch):
    monkeypatch.setattr(trafilatura, "fetch_url", lambda url: "<html></html>")
    monkeypatch.setattr(trafilatura, "extract", lambda html: None)
    assert default_fetch("https://docs.example.com/js-only") is None


def test_default_fetch_returns_extracted_text(monkeypatch):
    monkeypatch.setattr(trafilatura, "fetch_url", lambda url: "<html>body</html>")
    monkeypatch.setattr(trafilatura, "extract", lambda html: "body text")
    assert default_fetch("https://docs.example.com/a") == "body text"


def test_fetch_failed_error_is_caught_by_fetch_pages(tmp_path):
    def raiser(url):
        raise FetchFailedError(f"download failed: {url}")

    pages = run(tmp_path, [score("https://docs.example.com/a")], raiser)
    assert pages == []
    log = [json.loads(l) for l in (tmp_path / "fetch_log.jsonl").read_text().splitlines()]
    assert log[0]["url"] == "https://docs.example.com/a"
