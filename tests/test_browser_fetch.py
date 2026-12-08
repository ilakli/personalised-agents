import json
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone

import personalised_agents.enrich.cli as enrich_cli
from personalised_agents.cli import main
from personalised_agents.curate.store import Decision, append_decision, domain_item_id
from personalised_agents.enrich.browser_fetch import backfill_title_only_pages
from personalised_agents.enrich.fetch import Download, FetchFailedError, PageRecord, load_pages
from personalised_agents.extract.records import HistoryRecord, write_jsonl

NOW = datetime(2026, 12, 8, 12, 0, tzinfo=timezone.utc)
SUMMARY = json.dumps({"usable": True, "summary": "Rendered summary."})
RENDERED_HTML = (
    "<html><head><title>Dynamic Guide</title></head><body><article>"
    + "".join(f"<p>Section {i}. Rendered JavaScript documentation content with real details.</p>" for i in range(6))
    + "</article></body></html>"
)
LOGIN_WALL_HTML = "<html><head><title>Sign in</title></head><body><p>Sign in to continue.</p></body></html>"


def test_backfill_only_retries_title_only_pages_and_respects_title_check(tmp_path):
    pages = [
        PageRecord(
            url="https://docs.example.com/already-ok",
            title="Already OK",
            domain="docs.example.com",
            text="Existing full text " * 20,
            status="ok",
            fetched_at=NOW.isoformat(),
            visit_count=2,
            total_dwell_seconds=120,
            score=240,
            summary="Existing summary",
            fetch_version=1,
        ),
        PageRecord(
            url="https://docs.example.com/spa",
            title="Dynamic Guide",
            domain="docs.example.com",
            text=None,
            status="degraded",
            fetched_at=NOW.isoformat(),
            visit_count=3,
            total_dwell_seconds=200,
            score=600,
            note="download failed: HTTP 403",
            fetch_version=1,
        ),
        PageRecord(
            url="https://docs.example.com/still-walled",
            title="Secret Board",
            domain="docs.example.com",
            text=None,
            status="degraded",
            fetched_at=NOW.isoformat(),
            visit_count=1,
            total_dwell_seconds=60,
            score=60,
            note="different page: Sign in",
            fetch_version=1,
        ),
    ]

    called = []

    def fake_browser(url):
        called.append(url)
        if url.endswith("/spa"):
            return Download(html=RENDERED_HTML, url=url)
        return Download(html=LOGIN_WALL_HTML, url=url)

    updated, upgraded = backfill_title_only_pages(
        pages, fake_browser, pages_dir=tmp_path / "pages", delay_seconds=0
    )
    assert called == ["https://docs.example.com/spa", "https://docs.example.com/still-walled"]
    assert upgraded == 1

    by_url = {p.url: p for p in updated}
    assert by_url["https://docs.example.com/already-ok"].summary == "Existing summary"
    assert by_url["https://docs.example.com/spa"].depth == "text"
    assert by_url["https://docs.example.com/spa"].note == "browser"
    assert by_url["https://docs.example.com/still-walled"].depth == "title"


def test_backfill_skips_410_and_signed_out_401_404(tmp_path):
    pages = [
        PageRecord(
            url="https://docs.example.com/gone", title="Gone", domain="docs.example.com",
            text=None, status="degraded", fetched_at=NOW.isoformat(),
            visit_count=1, total_dwell_seconds=60, score=60, note="download failed: HTTP 410", fetch_version=1,
        ),
        PageRecord(
            url="https://docs.example.com/private", title="Dynamic Guide", domain="docs.example.com",
            text=None, status="degraded", fetched_at=NOW.isoformat(),
            visit_count=1, total_dwell_seconds=60, score=60, note="download failed: HTTP 401", fetch_version=1,
        ),
    ]
    called = []

    def fake_browser(url):
        called.append(url)
        return Download(html=RENDERED_HTML, url=url)

    # Signed-out skips both 410 and 401
    _, upgraded = backfill_title_only_pages(pages, fake_browser, pages_dir=tmp_path / "p1", delay_seconds=0, signed_in=False)
    assert called == []
    assert upgraded == 0

    # Signed-in retries 401 but still skips 410
    _, upgraded = backfill_title_only_pages(pages, fake_browser, pages_dir=tmp_path / "p2", delay_seconds=0, signed_in=True)
    assert called == ["https://docs.example.com/private"]
    assert upgraded == 1


def test_enrich_cli_browser_flag_and_missing_profile_guard(tmp_path, monkeypatch, capsys):
    history = tmp_path / "history.jsonl"
    decisions = tmp_path / "decisions.jsonl"
    review = tmp_path / "review"
    corpus = tmp_path / "corpus"
    profile_dir = tmp_path / "browser_profile"

    write_jsonl(
        [
            HistoryRecord(
                url="https://docs.example.com/js-app",
                title="Dynamic Guide",
                browser="chrome",
                visit_times=(NOW - timedelta(hours=1),),
                session_ids=("chrome-0001",),
                dwell_seconds=(180,),
            )
        ],
        history,
    )

    def failing_http(url):
        raise FetchFailedError("HTTP 403")

    @contextmanager
    def fake_browser_cm(*, profile_dir=None, timeout_ms=20_000):
        yield lambda url: Download(html=RENDERED_HTML, url=url)

    class FakeBatch:
        def run(self, requests):
            return {r["custom_id"]: SUMMARY for r in requests}

    monkeypatch.setattr(enrich_cli, "FETCH_FN", failing_http)
    monkeypatch.setattr(enrich_cli, "BROWSER_FETCHER_CM", fake_browser_cm)
    monkeypatch.setattr(enrich_cli, "make_batch_client", lambda config: FakeBatch())

    base = [
        "--history", str(history),
        "--decisions", str(decisions),
        "--review-dir", str(review),
        "--corpus-dir", str(corpus),
        "--captures-dir", str(tmp_path / "empty_captures"),
        "--browser-profile-dir", str(profile_dir),
    ]
    assert main(["enrich", "--filter", *base]) == 0
    append_decision(
        decisions,
        Decision(item_id=domain_item_id("docs.example.com"), mode="domains", verdict="keep", ts=NOW.isoformat()),
    )

    # --use-profile without creating profile fails cleanly
    assert main(["enrich", "--confirmed", "--browser", "--use-profile", *base]) == 1
    assert "--browser-login" in capsys.readouterr().err

    # Signed-out --browser upgrades the 403 page and summarises it
    assert main(["enrich", "--confirmed", "--browser", *base]) == 0
    out = capsys.readouterr().out
    assert "Browser fallback upgraded 1 title-only page(s)." in out
    pages = load_pages(corpus / "pages")
    assert len(pages) == 1
    assert pages[0].depth == "text"
    assert pages[0].summary == "Rendered summary."
