import json
from datetime import datetime, timezone

import pytest

from personalised_agents.capture.launchd import render_plist
from personalised_agents.capture.server import CaptureApp, MAX_BODY_BYTES
from personalised_agents.capture.store import (
    ensure_token,
    import_jsonl,
    load_capture,
    load_captures,
    normalize_capture,
    save_capture,
)
from personalised_agents.cli import main
from personalised_agents.enrich.filtering import is_blocked_url

NOW = datetime(2026, 12, 8, 12, 0, tzinfo=timezone.utc)


def _sample_payload(url="https://docs.example.com/guide", text=None):
    return {
        "url": url,
        "title": "Setup Guide",
        "text": text or ("Detailed guide content about configuring the service. " * 6),
        "kind": "article",
        "metadata": {"description": "How to configure the service.", "creator": ["Jane"]},
        "canonical_url": url,
        "captured_at": NOW.isoformat(),
        "dwell_seconds": 45,
        "source": "extension",
    }


def test_normalize_and_save_capture_roundtrip(tmp_path):
    cap = normalize_capture(_sample_payload(), now=NOW)
    assert cap is not None
    assert cap.domain == "docs.example.com"
    assert cap.source == "extension"

    stored, path = save_capture(cap, tmp_path / "captures")
    assert stored is True
    assert path.exists()

    loaded = load_capture("https://docs.example.com/guide", tmp_path / "captures")
    assert loaded == cap
    assert len(load_captures(tmp_path / "captures")) == 1


def test_save_capture_keeps_longer_text_and_accumulates_dwell(tmp_path):
    captures_dir = tmp_path / "captures"
    long_text = "Long detailed article text about distributed systems. " * 20
    short_text = "Short snippet of text that is still long enough to pass. " * 3

    first = normalize_capture(_sample_payload(text=long_text), now=NOW)
    second = normalize_capture({**_sample_payload(text=short_text), "dwell_seconds": 30}, now=NOW)
    assert first and second

    save_capture(first, captures_dir)
    save_capture(second, captures_dir)

    loaded = load_capture(first.url, captures_dir)
    assert loaded is not None
    assert loaded.text == long_text.strip()
    assert loaded.dwell_seconds == 75  # 45 + 30


def test_normalize_rejects_non_http_and_empty_captures():
    assert normalize_capture({"url": "chrome://extensions", "title": "Ext", "text": "x" * 200}) is None
    assert normalize_capture({"url": "https://docs.example.com/a", "title": "Empty", "text": "hi"}) is None
    # Metadata-only with descriptive field is accepted
    meta_only = normalize_capture(
        {
            "url": "https://docs.example.com/video",
            "title": "Demo Video",
            "text": "",
            "kind": "video",
            "metadata": {"description": "A walkthrough of the system."},
        },
        now=NOW,
    )
    assert meta_only is not None
    assert meta_only.text is None
    assert meta_only.metadata["description"] == "A walkthrough of the system."


def test_import_jsonl_filters_blocked_urls_and_handles_torn_lines(tmp_path):
    jsonl = tmp_path / "export.jsonl"
    lines = [
        json.dumps(_sample_payload("https://docs.example.com/a")),
        json.dumps(_sample_payload("https://mybank.example.com/account")),
        "{broken json line",
        json.dumps({"url": "https://docs.example.com/tiny", "title": "Tiny", "text": "short"}),
    ]
    jsonl.write_text("\n".join(lines) + "\n", encoding="utf-8")

    summary = import_jsonl(jsonl, tmp_path / "captures", is_blocked=is_blocked_url)
    assert summary.stored == 1
    assert summary.blocked == 1
    assert summary.skipped == 2
    assert load_capture("https://docs.example.com/a", tmp_path / "captures") is not None
    assert load_capture("https://mybank.example.com/account", tmp_path / "captures") is None


def test_ensure_token_creates_and_reuses_secret(tmp_path):
    token_path = tmp_path / "capture_token"
    first = ensure_token(token_path)
    second = ensure_token(token_path)
    assert first == second
    assert len(first) >= 32
    assert (token_path.stat().st_mode & 0o777) == 0o600


@pytest.fixture
def capture_app(tmp_path):
    captures_dir = tmp_path / "captures"
    token = "test-secret-token-12345"
    app = CaptureApp(captures_dir=captures_dir, token=token, is_blocked=is_blocked_url)
    return {"app": app, "token": token, "captures_dir": captures_dir}


def test_server_requires_token_host_and_allowed_origin(capture_app):
    app = capture_app["app"]
    token = capture_app["token"]

    # Missing token -> 401
    resp = app.handle("GET", "/health", {"Host": "127.0.0.1:18423"})
    assert resp.status == 401

    # Bad Host -> 403
    resp = app.handle("GET", "/health", {"Host": "evil.example.com", "X-Capture-Token": token})
    assert resp.status == 403

    # Bad Origin -> 403
    resp = app.handle(
        "GET", "/health",
        {"Host": "127.0.0.1:18423", "X-Capture-Token": token, "Origin": "https://evil.example.com"},
    )
    assert resp.status == 403

    # Valid chrome-extension Origin + token -> 200 with CORS echo
    resp = app.handle(
        "GET", "/health",
        {"Host": "127.0.0.1:18423", "X-Capture-Token": token, "Origin": "chrome-extension://abcdef"},
    )
    assert resp.status == 200
    assert json.loads(resp.body) == {"ok": True, "captured_count": 0}
    assert resp.headers.get("Access-Control-Allow-Origin") == "chrome-extension://abcdef"

    # OPTIONS preflight allowed without token
    resp = app.handle(
        "OPTIONS", "/capture",
        {"Host": "127.0.0.1:18423", "Origin": "chrome-extension://abcdef"},
    )
    assert resp.status == 204
    assert resp.headers.get("Access-Control-Allow-Origin") == "chrome-extension://abcdef"


def test_server_post_single_and_batch_respects_privacy_blocklist(capture_app):
    app = capture_app["app"]
    headers = {
        "Host": "127.0.0.1:18423",
        "X-Capture-Token": capture_app["token"],
        "Content-Type": "application/json",
    }

    # Single capture
    resp = app.handle(
        "POST", "/capture", headers,
        json.dumps(_sample_payload("https://docs.example.com/one")).encode("utf-8"),
    )
    assert resp.status == 200
    assert json.loads(resp.body)["stored"] is True

    # Blocked URL is rejected without storing
    resp = app.handle(
        "POST", "/capture", headers,
        json.dumps(_sample_payload("https://bank.example.com/balances")).encode("utf-8"),
    )
    assert resp.status == 200
    assert json.loads(resp.body) == {"stored": False, "reason": "blocked"}

    # Oversized body rejected
    resp = app.handle("POST", "/capture", headers, b"x" * (MAX_BODY_BYTES + 1))
    assert resp.status == 413

    # Batch capture
    batch = {
        "captures": [
            _sample_payload("https://docs.example.com/two"),
            _sample_payload("https://auth.example.com/login"),
            {"url": "https://docs.example.com/short", "title": "x", "text": "tiny"},
        ]
    }
    resp = app.handle(
        "POST", "/captures/batch", headers, json.dumps(batch).encode("utf-8"),
    )
    assert resp.status == 200
    assert json.loads(resp.body) == {"stored": 1, "skipped": 1, "blocked": 1}

    assert len(load_captures(capture_app["captures_dir"])) == 2


def test_render_plist_targets_local_capture_server(tmp_path):
    plist = render_plist(
        python_executable="/usr/local/bin/python3",
        repo_root=tmp_path,
        port=18423,
        log_dir=tmp_path / "logs",
    )
    assert "com.personalised-agents.capture" in plist
    assert "personalised_agents.cli" in plist
    assert "--serve" in plist
    assert "18423" in plist


def test_capture_cli_token_import_and_status(tmp_path, capsys):
    captures_dir = tmp_path / "captures"
    token_path = tmp_path / "capture_token"
    cfg = tmp_path / "config.yaml"
    cfg.write_text("capture:\n  port: 18423\n", encoding="utf-8")

    assert main([
        "capture", "--token", "--config", str(cfg),
        "--captures-dir", str(captures_dir), "--token-path", str(token_path),
    ]) == 0
    out = capsys.readouterr().out
    assert "http://127.0.0.1:18423" in out

    jsonl = tmp_path / "in.jsonl"
    jsonl.write_text(json.dumps(_sample_payload("https://docs.example.com/x")) + "\n", encoding="utf-8")
    assert main([
        "capture", "--import-jsonl", str(jsonl), "--config", str(cfg),
        "--captures-dir", str(captures_dir),
    ]) == 0
    assert "stored 1" in capsys.readouterr().out.lower()

    assert main([
        "capture", "--status", "--config", str(cfg),
        "--captures-dir", str(captures_dir),
    ]) == 0
    status_out = capsys.readouterr().out
    assert "1 captured pages" in status_out
    assert "docs.example.com" in status_out
