import io
import json
from datetime import datetime, timezone

from personalised_agents.capture.store import load_capture
from personalised_agents.enrich.clusters import Cluster, write_clusters
from personalised_agents.enrich.fetch import PageRecord, write_page
from personalised_agents.mcp.server import MCPHandler, serve_stdio

NOW = datetime(2026, 12, 8, 12, 0, tzinfo=timezone.utc)


def _call(handler: MCPHandler, name: str, arguments=None, req_id=1):
    resp = handler.handle_message({
        "jsonrpc": "2.0",
        "id": req_id,
        "method": "tools/call",
        "params": {"name": name, "arguments": arguments or {}},
    })
    assert resp is not None
    result = resp["result"]
    return json.loads(result["content"][0]["text"]), result["isError"]


def test_mcp_initialize_list_and_ingest_enforces_privacy_blocklist(tmp_path):
    cfg = tmp_path / "config.yaml"
    cfg.write_text(f"enrich:\n  corpus_dir: {tmp_path / 'corpus'}\n", encoding="utf-8")
    captures_dir = tmp_path / "captures"
    handler = MCPHandler(
        config_path=cfg,
        captures_dir=captures_dir,
        status_fn=lambda _c: {"phases": [], "next": {"step": "extract"}},
    )

    init = handler.handle_message({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert init["result"]["serverInfo"]["name"] == "personalised-agents"
    assert handler.handle_message({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None

    tools_resp = handler.handle_message({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    tool_names = {t["name"] for t in tools_resp["result"]["tools"]}
    assert tool_names == {
        "pa_status",
        "pa_capture_status",
        "pa_list_connectors",
        "pa_ingest_documents",
        "pa_corpus_summary",
        "pa_search_memory",
        "pa_read_memory",
    }

    status_data, is_err = _call(handler, "pa_status")
    assert not is_err
    assert status_data["next"]["step"] == "extract"

    ingest_data, is_err = _call(
        handler,
        "pa_ingest_documents",
        {
            "documents": [
                {
                    "url": "https://local.library/notion/architecture",
                    "title": "System Architecture",
                    "text": "Detailed notes pulled from Notion MCP about building a local personal fine-tuning lab.",
                    "kind": "article",
                    "source": "agent:notion",
                },
                {
                    "url": "https://mybank.example.com/checking",
                    "title": "Checking Account",
                    "text": "Sensitive financial record that must be blocked before writing to disk.",
                    "source": "agent:bank",
                },
            ]
        },
    )
    assert not is_err
    assert ingest_data["stored"] == 1
    assert ingest_data["blocked"] == 1
    assert ingest_data["skipped"] == 0
    assert load_capture("https://local.library/notion/architecture", captures_dir) is not None
    assert load_capture("https://mybank.example.com/checking", captures_dir) is None

    cap_status, is_err = _call(handler, "pa_capture_status")
    assert not is_err
    assert cap_status["total"] == 1
    assert cap_status["sources"] == {"agent:notion": 1}


def test_mcp_corpus_summary_and_stdio_loop(tmp_path):
    corpus_dir = tmp_path / "corpus"
    cfg = tmp_path / "config.yaml"
    cfg.write_text(f"enrich:\n  corpus_dir: {corpus_dir}\n", encoding="utf-8")

    p1 = PageRecord(
        url="https://docs.example.com/a", title="Doc A", domain="docs.example.com",
        text="Full readable content " * 20, status="ok", fetched_at=NOW.isoformat(),
        visit_count=2, total_dwell_seconds=120, score=240, summary="Summary A", fetch_version=1,
    )
    p2 = PageRecord(
        url="https://docs.example.com/b", title="Doc B", domain="docs.example.com",
        text=None, status="degraded", fetched_at=NOW.isoformat(),
        visit_count=1, total_dwell_seconds=60, score=60, note="download failed: HTTP 404", fetch_version=1,
    )
    write_page(p1, corpus_dir / "pages")
    write_page(p2, corpus_dir / "pages")
    write_clusters(
        [
            Cluster(
                cluster_id=0,
                label="Systems",
                top_domains=("docs.example.com",),
                size=2,
                page_ids=(p1.page_id, p2.page_id),
            )
        ],
        corpus_dir / "clusters.json",
    )

    handler = MCPHandler(config_path=cfg, captures_dir=tmp_path / "captures")
    stdin = io.StringIO(
        json.dumps({"jsonrpc": "2.0", "id": 10, "method": "tools/call", "params": {"name": "pa_corpus_summary", "arguments": {}}}) + "\n"
        + json.dumps({"jsonrpc": "2.0", "id": 11, "method": "ping"}) + "\n"
    )
    stdout = io.StringIO()
    assert serve_stdio(handler, stdin=stdin, stdout=stdout) == 0

    lines = [json.loads(line) for line in stdout.getvalue().splitlines() if line.strip()]
    assert len(lines) == 2
    summary = json.loads(lines[0]["result"]["content"][0]["text"])
    assert summary["total_pages"] == 2
    assert summary["depths"] == {"text": 1, "metadata": 0, "title": 1}
    assert summary["clusters"][0]["readable_pct"] == 50.0
    assert lines[1]["result"] == {}


def test_mcp_search_and_read_memory_across_captures_and_corpus(tmp_path):
    corpus_dir = tmp_path / "corpus"
    captures_dir = tmp_path / "captures"
    cfg = tmp_path / "config.yaml"
    cfg.write_text(f"enrich:\n  corpus_dir: {corpus_dir}\n", encoding="utf-8")

    p1 = PageRecord(
        url="https://docs.example.com/sourdough", title="Sourdough Bread Guide", domain="docs.example.com",
        text="High hydration sourdough starter fermentation tips and Dutch oven baking temperatures.",
        status="ok", fetched_at=NOW.isoformat(),
        visit_count=4, total_dwell_seconds=300, score=1200, summary="Guide to baking sourdough bread.", fetch_version=1,
    )
    write_page(p1, corpus_dir / "pages")

    handler = MCPHandler(config_path=cfg, captures_dir=captures_dir)
    _call(handler, "pa_ingest_documents", {
        "documents": [
            {
                "url": "https://books.example.com/thinking-in-systems",
                "title": "Thinking in Systems by Donella Meadows",
                "text": "Feedback loops, stocks and flows, and leverage points for complex systems design.",
                "source": "goodreads",
            },
        ]
    })

    hits_data, is_err = _call(handler, "pa_search_memory", {"query": "leverage points systems"})
    assert not is_err
    assert hits_data["count"] == 1
    hit = hits_data["hits"][0]
    assert hit["domain"] == "books.example.com"
    assert "leverage points" in hit["snippet"].lower()

    # Domain filter narrows results cleanly
    filtered, is_err = _call(handler, "pa_search_memory", {"query": "sourdough", "domain": "books.example.com"})
    assert not is_err and filtered["count"] == 0

    found_corpus, is_err = _call(handler, "pa_search_memory", {"query": "sourdough", "domain": "docs.example.com"})
    assert not is_err and found_corpus["count"] == 1

    # Read full text by page_id
    full, is_err = _call(handler, "pa_read_memory", {"ref": hit["page_id"]})
    assert not is_err
    assert full["title"] == "Thinking in Systems by Donella Meadows"
    assert "Feedback loops" in full["text"]

    missing, is_err = _call(handler, "pa_read_memory", {"ref": "nonexistent-id"})
    assert is_err and "No local memory found" in missing["error"]
