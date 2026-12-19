import json
from datetime import datetime, timedelta, timezone

import pytest

import personalised_agents.enrich.cli as enrich_cli
from personalised_agents.capture.store import normalize_capture, save_capture
from personalised_agents.cli import main
from personalised_agents.curate.store import Decision, append_decision, domain_item_id
from personalised_agents.enrich.fetch import Download, coverage, load_pages
from personalised_agents.enrich.filtering import is_blocked_url
from personalised_agents.enrich.search import is_search_url, parse_search_query
from personalised_agents.enrich.trails import build_trails
from personalised_agents.extract.records import HistoryRecord, write_jsonl

NOW = datetime(2026, 12, 8, 12, 0, tzinfo=timezone.utc)
SUMMARY = json.dumps({"usable": True, "summary": "Captured summary."})
PAGE_HTML = (
    "<html><head><title>Title</title></head><body><article>"
    + "".join(f"<p>Paragraph {i}. Real article prose long enough to read cleanly.</p>" for i in range(5))
    + "</article></body></html>"
)


def _rec(url, title="Title", session="chrome-0001", minutes=0, dwell=120):
    return HistoryRecord(
        url=url,
        title=title,
        browser="chrome",
        visit_times=(NOW - timedelta(hours=2) + timedelta(minutes=minutes),),
        session_ids=(session,),
        dwell_seconds=(dwell,),
    )


def _keep(decisions_path, domain):
    append_decision(
        decisions_path,
        Decision(
            item_id=domain_item_id(domain),
            mode="domains",
            verdict="keep",
            ts=NOW.isoformat(),
        ),
    )


def test_parse_search_query_recognizes_search_engines_and_ignores_apps():
    assert parse_search_query("https://www.google.com/search?q=lora+fine+tuning&oq=lora") == "lora fine tuning"
    assert parse_search_query("https://www.google.co.uk/search?q=london+coffee") == "london coffee"
    assert parse_search_query("https://duckduckgo.com/?q=python+trafilatura") == "python trafilatura"
    assert parse_search_query("https://kagi.com/search?q=qwen+3.5") == "qwen 3.5"
    assert parse_search_query("https://docs.google.com/document/d/123?q=ignored") is None
    assert parse_search_query("https://docs.example.com/search?q=foo") is None
    assert is_search_url("https://www.google.com/search?tbm=isch") is True
    assert is_search_url("https://docs.google.com/document/d/123") is False


def test_trails_attach_search_query_field():
    trails = build_trails([
        _rec("https://www.google.com/search?q=modal+vllm+gpu", title="modal vllm gpu - Google Search", minutes=0),
        _rec("https://docs.example.com/vllm", title="vLLM Guide", minutes=2),
    ])
    assert len(trails) == 1
    assert trails[0].pages[0]["query"] == "modal vllm gpu"
    assert "query" not in trails[0].pages[1]


def test_enrich_prefers_local_captures_and_skips_search_and_trails_only_domains(tmp_path, monkeypatch, capsys):
    history = tmp_path / "history.jsonl"
    captures_dir = tmp_path / "captures"
    decisions = tmp_path / "decisions.jsonl"
    review = tmp_path / "review"
    corpus = tmp_path / "corpus"
    cfg = tmp_path / "config.yaml"
    cfg.write_text(
        "enrich:\n"
        "  top_pages: 10\n"
        "  fetch_delay_seconds: 0\n"
        "  trails_only_domains:\n"
        "    - dash.example.com\n",
        encoding="utf-8",
    )

    write_jsonl(
        [
            _rec("https://www.google.com/search?q=personal+llm", title="personal llm - Google Search", minutes=0, dwell=900),
            _rec("https://dash.example.com/metrics", title="Metrics Dashboard", minutes=2, dwell=800),
            _rec("https://private.example.com/doc/1", title="Private Spec", minutes=4, dwell=600),
            _rec("https://docs.example.com/public", title="Title", minutes=6, dwell=300),
        ],
        history,
    )

    # Save a local capture for the login-walled doc + an extra capture not in history.jsonl
    cap1 = normalize_capture({
        "url": "https://private.example.com/doc/1",
        "title": "Private Spec",
        "text": "Full authenticated specification text captured directly in Chrome. " * 6,
        "kind": "article",
        "source": "extension",
        "dwell_seconds": 90,
    }, now=NOW)
    cap2 = normalize_capture({
        "url": "https://private.example.com/doc/mobile",
        "title": "Mobile Chat Note",
        "text": "Conversation imported from official export that never appeared in browser history. " * 6,
        "kind": "discussion",
        "source": "claude",
        "dwell_seconds": 180,
    }, now=NOW)
    assert cap1 and cap2
    save_capture(cap1, captures_dir)
    save_capture(cap2, captures_dir)

    fetched_urls = []

    def fake_fetch(url):
        fetched_urls.append(url)
        return Download(html=PAGE_HTML, url=url)

    class FakeBatch:
        def run(self, requests):
            return {r["custom_id"]: SUMMARY for r in requests}

    monkeypatch.setattr(enrich_cli, "FETCH_FN", fake_fetch)
    monkeypatch.setattr(enrich_cli, "make_batch_client", lambda config: FakeBatch())

    base_args = [
        "--config", str(cfg),
        "--history", str(history),
        "--decisions", str(decisions),
        "--review-dir", str(review),
        "--corpus-dir", str(corpus),
        "--captures-dir", str(captures_dir),
    ]
    assert main(["enrich", "--filter", *base_args]) == 0
    for dom in ("www.google.com", "dash.example.com", "private.example.com", "docs.example.com"):
        _keep(decisions, dom)

    assert main(["enrich", "--confirmed", *base_args]) == 0

    # Only the public uncaptured page hit the network; search, trails-only dashboard, and captures did not.
    assert fetched_urls == ["https://docs.example.com/public"]

    pages = {p.url: p for p in load_pages(corpus / "pages")}
    assert "https://www.google.com/search?q=personal+llm" not in pages
    assert "https://dash.example.com/metrics" not in pages
    assert "https://private.example.com/doc/1" in pages
    assert "https://private.example.com/doc/mobile" in pages
    assert pages["https://private.example.com/doc/1"].note == "captured: extension"
    assert pages["https://private.example.com/doc/mobile"].note == "captured: claude"
    assert "From local captures/imports: 2" in coverage(list(pages.values()))

    # Trails still preserve both the Google search query and the dashboard visit!
    trails = [json.loads(line) for line in (corpus / "trails.jsonl").read_text().splitlines()]
    assert len(trails) == 1
    trail_urls = [entry["url"] for entry in trails[0]["pages"]]
    assert "https://www.google.com/search?q=personal+llm" in trail_urls
    assert "https://dash.example.com/metrics" in trail_urls
    assert trails[0]["pages"][0]["query"] == "personal llm"


def test_localhost_is_blocked_and_captures_prioritized_within_max_pages(tmp_path, monkeypatch):
    assert is_blocked_url("http://localhost:3000/dev") is True
    assert is_blocked_url("http://127.0.0.1:8080/api") is True
    assert is_blocked_url("http://app.localhost/page") is True

    history = tmp_path / "history.jsonl"
    captures_dir = tmp_path / "captures"
    decisions = tmp_path / "decisions.jsonl"
    review = tmp_path / "review"
    corpus = tmp_path / "corpus"
    cfg = tmp_path / "config.yaml"
    cfg.write_text("enrich:\n  top_pages: 2\n  fetch_delay_seconds: 0\n", encoding="utf-8")

    # Two high-score web pages would normally fill top_pages=2 and drop a low-score capture
    write_jsonl(
        [
            _rec("https://docs.example.com/high-1", dwell=1800),
            _rec("https://docs.example.com/high-2", dwell=1800, minutes=1),
            _rec("https://dash.example.com/app", dwell=1800, minutes=2),
        ],
        history,
    )
    cap = normalize_capture({
        "url": "https://books.example.com/book/1",
        "title": "Imported Book",
        "text": "Imported book review and reading notes that must not be cut off by visit counts. " * 3,
        "kind": "book",
        "source": "goodreads",
        "dwell_seconds": 120,
    }, now=NOW)
    assert cap
    save_capture(cap, captures_dir)

    class FakeBatch:
        def run(self, requests):
            return {r["custom_id"]: SUMMARY for r in requests}

    monkeypatch.setattr(enrich_cli, "FETCH_FN", lambda url: Download(html=PAGE_HTML, url=url))
    monkeypatch.setattr(enrich_cli, "make_batch_client", lambda config: FakeBatch())

    base_args = [
        "--config", str(cfg),
        "--history", str(history),
        "--decisions", str(decisions),
        "--review-dir", str(review),
        "--corpus-dir", str(corpus),
        "--captures-dir", str(captures_dir),
    ]
    assert main(["enrich", "--filter", *base_args]) == 0
    for dom in ("docs.example.com", "books.example.com", "dash.example.com"):
        _keep(decisions, dom)

    assert main(["enrich", "--confirmed", "--trails-only", "dash.example.com", *base_args]) == 0
    pages = {p.url: p for p in load_pages(corpus / "pages")}
    assert "https://books.example.com/book/1" in pages
    assert "https://dash.example.com/app" not in pages
    assert len(pages) == 2
