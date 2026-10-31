import json
from dataclasses import asdict, replace
from datetime import datetime, timezone

import pytest
import trafilatura

from personalised_agents.enrich.fetch import (
    FETCH_VERSION,
    Download,
    FetchFailedError,
    PageRecord,
    coverage,
    default_fetch,
    fetch_pages,
    load_pages,
    merge_duplicates,
    write_page,
)
from personalised_agents.enrich.scoring import UrlScore

NOW = datetime(2026, 8, 31, tzinfo=timezone.utc)

PARAGRAPH = (
    "Compost needs a balance of green and brown material. Greens such as kitchen "
    "scraps bring nitrogen; browns such as dry leaves bring carbon. "
)


def html(title="T", *, paragraphs=3, head=""):
    body = "".join(f"<p>Step {i}. {PARAGRAPH}</p>" for i in range(paragraphs))
    return f"<html><head><title>{title}</title>{head}</head><body><article>{body}</article></body></html>"


def serve(page_html):
    return lambda url: Download(html=page_html, url=url)


def score(url: str, s: int = 100, title: str = "T", visits: int = 2, dwell: int = 50) -> UrlScore:
    return UrlScore(
        url=url, title=title, domain="docs.example.com",
        visit_count=visits, total_dwell_seconds=dwell, score=s,
    )


def stored(url, **fields):
    defaults = dict(
        title="T", domain="docs.example.com", text="old text", status="ok",
        fetched_at="2026-08-01T00:00:00+00:00", visit_count=1, total_dwell_seconds=10,
        score=10, summary="Old summary.", fetch_version=FETCH_VERSION,
    )
    return PageRecord(url=url, **{**defaults, **fields})


def run(tmp_path, scores, fetch_fn, max_pages=10):
    return fetch_pages(
        scores, fetch_fn,
        max_pages=max_pages, delay_seconds=0,
        pages_dir=tmp_path / "pages", log_path=tmp_path / "fetch_log.jsonl",
        now_fn=lambda: NOW,
    )


def test_a_readable_page_keeps_its_text_kind_and_canonical(tmp_path):
    head = '<meta property="og:type" content="article"><link rel="canonical" href="/a">'
    [page] = run(tmp_path, [score("https://docs.example.com/a?utm_source=x")], serve(html(head=head)))
    assert (page.status, page.depth, page.kind) == ("ok", "text", "article")
    assert "green and brown" in page.text
    assert page.canonical_url == "https://docs.example.com/a"
    assert page.fetch_version == FETCH_VERSION
    assert (tmp_path / "pages" / f"{page.page_id}.json").exists()


def test_structured_data_alone_is_enough(tmp_path):
    head = '<meta property="og:description" content="A guide to worm bins.">'
    [page] = run(tmp_path, [score("https://docs.example.com/a")], serve(html(paragraphs=0, head=head)))
    assert (page.status, page.depth, page.text) == ("ok", "metadata", None)
    assert page.metadata["description"] == "A guide to worm bins."


def test_a_wall_becomes_title_only_with_its_reason(tmp_path):
    wall = html(title="Before you continue to Docs", paragraphs=1)
    [page] = run(tmp_path, [score("https://docs.example.com/a", title="Worm bins")], serve(wall))
    assert (page.status, page.depth, page.text) == ("degraded", "title", None)
    assert page.note == "different page: Before you continue to Docs"


def test_a_page_behind_a_paywall_keeps_its_metadata_and_says_so(tmp_path):
    head = '<meta property="og:description" content="Microbes warm a compost heap.">'
    walled = html(paragraphs=2, head=head).replace("</article>", "<p>Subscribe to continue reading.</p></article>")
    [page] = run(tmp_path, [score("https://docs.example.com/a")], serve(walled))
    assert (page.status, page.depth, page.text) == ("ok", "metadata", None)
    assert page.note == "walled: subscribe to continue"


def test_nothing_beyond_the_title_is_title_only(tmp_path):
    [page] = run(tmp_path, [score("https://docs.example.com/a")], serve(html(paragraphs=0)))
    assert page.depth == "title"
    assert page.note.startswith("no content")


def test_download_failures_are_logged_and_kept_as_title_only(tmp_path):
    def boom(url):
        raise FetchFailedError("HTTP 403: " + url)

    [page] = run(tmp_path, [score("https://docs.example.com/a")], boom)
    assert (page.status, page.title) == ("degraded", "T")
    assert page.note == "download failed: HTTP 403: https://docs.example.com/a"
    log = [json.loads(l) for l in (tmp_path / "fetch_log.jsonl").read_text().splitlines()]
    assert log == [{"url": "https://docs.example.com/a", "error": "HTTP 403: https://docs.example.com/a"}]


def test_max_pages_limits_fetching(tmp_path):
    calls = []
    scores = [score(f"https://docs.example.com/{i}", s=100 - i) for i in range(5)]
    run(tmp_path, scores, lambda url: calls.append(url) or Download(html(), url), max_pages=2)
    assert len(calls) == 2


def test_load_pages_roundtrips_sorted(tmp_path):
    run(
        tmp_path,
        [score("https://docs.example.com/low", 10), score("https://docs.example.com/high", 90)],
        serve(html()),
    )
    loaded = load_pages(tmp_path / "pages")
    assert [p.score for p in loaded] == [90, 10]
    assert isinstance(loaded[0], PageRecord)


def test_page_id_is_stable_hex(tmp_path):
    [page] = run(tmp_path, [score("https://docs.example.com/a")], serve(html()))
    assert len(page.page_id) == 16
    int(page.page_id, 16)


def test_records_written_before_page_reading_still_load(tmp_path):
    old = {
        "url": "https://docs.example.com/a", "title": "T", "domain": "docs.example.com",
        "text": "body", "status": "ok", "fetched_at": "t", "visit_count": 1,
        "total_dwell_seconds": 60, "score": 60, "summary": "S.",
    }
    (tmp_path / "pages").mkdir()
    (tmp_path / "pages" / "old.json").write_text(json.dumps(old))
    [page] = load_pages(tmp_path / "pages")
    assert (page.fetch_version, page.kind, page.metadata, page.depth) == (0, "page", {}, "text")


def test_pages_already_read_are_kept_with_their_summary(tmp_path):
    write_page(stored("https://docs.example.com/a"), tmp_path / "pages")

    def never(url):
        raise AssertionError("a page already read must not be downloaded again")

    [page] = run(tmp_path, [score("https://docs.example.com/a", s=99, visits=3, dwell=33)], never)
    assert (page.summary, page.text) == ("Old summary.", "old text")
    assert (page.score, page.visit_count, page.total_dwell_seconds) == (99, 3, 33)
    assert load_pages(tmp_path / "pages")[0].score == 99


def test_title_only_pages_and_older_records_are_read_again(tmp_path):
    write_page(stored("https://docs.example.com/thin", status="degraded", text=None, note="download failed: x"),
               tmp_path / "pages")
    write_page(stored("https://docs.example.com/old", fetch_version=0), tmp_path / "pages")
    calls = []
    pages = run(
        tmp_path,
        [score("https://docs.example.com/thin"), score("https://docs.example.com/old")],
        lambda url: calls.append(url) or Download(html(), url),
    )
    assert sorted(calls) == ["https://docs.example.com/old", "https://docs.example.com/thin"]
    assert all(p.depth == "text" and p.summary is None for p in pages)


def test_an_older_record_whose_download_fails_keeps_what_it_had(tmp_path):
    # Upgrading a corpus re-reads every page; a site that now 404s or
    # rate-limits must not cost a page its text and summary.
    write_page(stored("https://docs.example.com/a", fetch_version=0), tmp_path / "pages")

    def boom(url):
        raise FetchFailedError("HTTP 429: " + url)

    [page] = run(tmp_path, [score("https://docs.example.com/a", s=99, visits=3, dwell=33)], boom)
    assert (page.status, page.text, page.summary) == ("ok", "old text", "Old summary.")
    assert (page.score, page.visit_count, page.total_dwell_seconds) == (99, 3, 33)
    assert page.fetch_version == 0  # so the next run tries the new reader again
    assert load_pages(tmp_path / "pages")[0].summary == "Old summary."
    log = [json.loads(l) for l in (tmp_path / "fetch_log.jsonl").read_text().splitlines()]
    assert [entry["url"] for entry in log] == ["https://docs.example.com/a"]


def test_an_older_record_that_now_reads_as_a_wall_becomes_title_only(tmp_path):
    # Only a failed download keeps the old record: a page that downloads and
    # fails the check was a wall all along.
    write_page(stored("https://docs.example.com/a", title="Worm bins", fetch_version=0), tmp_path / "pages")
    wall = html(title="Before you continue to Docs", paragraphs=1)
    [page] = run(tmp_path, [score("https://docs.example.com/a", title="Worm bins")], serve(wall))
    assert (page.depth, page.summary) == ("title", None)
    assert page.note == "different page: Before you continue to Docs"


def test_pages_with_one_canonical_merge_and_the_extra_file_goes(tmp_path):
    head = '<link rel="canonical" href="https://docs.example.com/watch?v=abc">'
    scores = [
        score("https://docs.example.com/watch?v=abc", s=100, visits=2, dwell=50),
        score("https://docs.example.com/watch?v=abc&t=31s", s=30, visits=1, dwell=30),
    ]
    pages = run(tmp_path, scores, serve(html(head=head)))
    assert [p.url for p in pages] == ["https://docs.example.com/watch?v=abc"]
    assert (pages[0].visit_count, pages[0].total_dwell_seconds, pages[0].score) == (3, 80, 240)
    assert [p.url for p in load_pages(tmp_path / "pages")] == ["https://docs.example.com/watch?v=abc"]


def page(url, *, s=10, title="T", canonical="https://docs.example.com/c", **fields):
    return stored(url, score=s, title=title, canonical_url=canonical, **fields)


def test_merge_keeps_the_page_already_in_the_corpus():
    kept = page("https://docs.example.com/old", s=10)
    new = page("https://docs.example.com/new", s=90)
    merged, absorbed = merge_duplicates([new, kept], known_urls={kept.url})
    assert [p.url for p in merged] == [kept.url]
    assert absorbed == [new]


def test_merge_prefers_a_readable_page_over_a_title_only_one():
    thin = page("https://docs.example.com/c", s=90, status="degraded", text=None, canonical=None)
    read = page("https://docs.example.com/c?t=31s", s=10)
    merged, _ = merge_duplicates([thin, read], known_urls={thin.url})
    assert [p.url for p in merged] == [read.url]


def test_pages_whose_titles_disagree_stay_apart():
    a = page("https://docs.example.com/a", title="Worm bins")
    b = page("https://docs.example.com/b", title="Tax returns")
    merged, absorbed = merge_duplicates([a, b], known_urls=set())
    assert {p.url for p in merged} == {a.url, b.url}
    assert absorbed == []


def test_coverage_counts_depths_kinds_and_why_pages_are_title_only():
    pages = [
        stored("https://docs.example.com/1", kind="video"),
        stored("https://docs.example.com/2", kind="video", text=None, metadata={"description": "d"},
               note="walled: sign in to continue"),
        stored("https://docs.example.com/3", status="degraded", text=None, note="download failed: HTTP 403"),
        replace(stored("https://docs.example.com/4", status="degraded", text=None, note="blocked: captcha"),
                domain="www.example.org"),
    ]
    assert coverage(pages).splitlines() == [
        "Read 4 pages: 1 with text, 1 from metadata alone, 2 title only.",
        "Kinds: video 2",
        "Walled, read from metadata alone: 1",
        "Title only, why: download failed 1 · blocked 1",
        "Title only, where: docs.example.com 1 · www.example.org 1",
    ]


class Response:
    def __init__(self, status, html, url):
        self.status, self.html, self.url = status, html, url


def test_default_fetch_raises_when_download_fails(monkeypatch):
    monkeypatch.setattr(trafilatura, "fetch_response", lambda url, decode: None)
    with pytest.raises(FetchFailedError):
        default_fetch("https://docs.example.com/missing")


def test_default_fetch_raises_on_an_error_status(monkeypatch):
    monkeypatch.setattr(trafilatura, "fetch_response",
                        lambda url, decode: Response(403, "<html>no</html>", url))
    with pytest.raises(FetchFailedError, match="HTTP 403"):
        default_fetch("https://docs.example.com/blocked")


def test_default_fetch_returns_the_html_and_where_it_ended(monkeypatch):
    monkeypatch.setattr(trafilatura, "fetch_response",
                        lambda url, decode: Response(200, "<html>body</html>", url + "/final"))
    assert default_fetch("https://docs.example.com/a") == Download(
        html="<html>body</html>", url="https://docs.example.com/a/final"
    )


def test_default_fetch_resolves_a_relative_final_url(monkeypatch):
    # urllib3 reports a relative redirect target as it was sent ("/watch?v=…").
    monkeypatch.setattr(trafilatura, "fetch_response",
                        lambda url, decode: Response(200, "<html>body</html>", "/b?x=1"))
    assert default_fetch("https://docs.example.com/a").url == "https://docs.example.com/b?x=1"


def test_default_fetch_gives_up_on_an_error_status_at_once(monkeypatch):
    # trafilatura's own policy retries 429s and 5xx with a 15 s backoff: about
    # two minutes per rate-limited page. A failed page is tried again next run.
    import trafilatura.downloads

    monkeypatch.setattr(trafilatura.downloads, "RETRY_STRATEGY", None)
    monkeypatch.setattr(trafilatura, "fetch_response",
                        lambda url, decode: Response(200, "<html>body</html>", url))
    default_fetch("https://docs.example.com/a")
    policy = trafilatura.downloads.RETRY_STRATEGY
    for status in (429, 500, 503):
        assert not policy.is_retry("GET", status, has_retry_after=True)
    assert policy.redirect == 2  # redirects are still followed


def test_page_records_serialise_to_json():
    record = stored("https://docs.example.com/a", metadata={"creator": ["Ada"]})
    assert json.loads(json.dumps(asdict(record)))["metadata"] == {"creator": ["Ada"]}
