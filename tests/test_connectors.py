import base64
import io
import json
import zipfile
from datetime import datetime, timezone

import personalised_agents.importers.cli as importers_cli
from personalised_agents.capture.store import load_capture, load_captures
from personalised_agents.cli import main
from personalised_agents.extract.records import HistoryRecord, write_jsonl
from personalised_agents.importers.github import parse_github_url

NOW = datetime(2026, 12, 8, 12, 0, tzinfo=timezone.utc)


def _write_docx(path, paragraphs):
    xml_body = "".join(
        f"<w:p><w:r><w:t>{p}</w:t></w:r></w:p>" for p in paragraphs
    )
    xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f"<w:body>{xml_body}</w:body></w:document>"
    )
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("word/document.xml", xml)


def test_folder_connector_imports_markdown_docx_html_and_skips_ignored_dirs(tmp_path, capsys):
    notes = tmp_path / "my-notes"
    notes.mkdir()
    (notes / "roadmap.md").write_text(
        "# Personal Mini-Lab Roadmap\n\n"
        + "We want local capture, clean evals, and LoRA fine-tuning on personal data. " * 3,
        encoding="utf-8",
    )
    _write_docx(
        notes / "design-doc.docx",
        [
            "Architecture Overview",
            "This document explains how local connectors feed the curation gate before training.",
        ],
    )
    (notes / "clip.html").write_text(
        "<html><body><article><h1>Saved Clip</h1>"
        + "<p>Readable HTML paragraph stored offline for future synthesis and review.</p>" * 3
        + "</article></body></html>",
        encoding="utf-8",
    )
    # Ignored directory and unsupported extension
    git_dir = notes / ".git"
    git_dir.mkdir()
    (git_dir / "config.txt").write_text("should never be imported " * 10, encoding="utf-8")
    (notes / "image.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 100)

    captures_dir = tmp_path / "captures"
    code = main([
        "import", "--folder", str(notes),
        "--captures-dir", str(captures_dir),
        "--json",
    ])
    assert code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["connector"] == "folder"
    assert payload["imported"] == 3
    assert payload["skipped_unsupported"] == 1

    md_cap = load_capture("https://local.library/my-notes/roadmap.md", captures_dir)
    assert md_cap is not None
    assert md_cap.title == "Personal Mini-Lab Roadmap"
    assert md_cap.source == "folder:my-notes"

    docx_cap = load_capture("https://local.library/my-notes/design-doc.docx", captures_dir)
    assert docx_cap is not None
    assert "local connectors feed the curation gate" in (docx_cap.text or "")

    # Verify enrich --filter surfaces local.library in candidate_domains.json
    history = tmp_path / "history.jsonl"
    write_jsonl(
        [
            HistoryRecord(
                url="https://docs.example.com/a", title="A", browser="chrome",
                visit_times=(NOW,), session_ids=("chrome-0001",), dwell_seconds=(60,),
            )
        ],
        history,
    )
    review_dir = tmp_path / "review"
    assert main([
        "enrich", "--filter",
        "--history", str(history),
        "--review-dir", str(review_dir),
        "--captures-dir", str(captures_dir),
    ]) == 0
    domains = [d["domain"] for d in json.loads((review_dir / "candidate_domains.json").read_text())["domains"]]
    assert "local.library" in domains


def test_github_url_parsing_and_connector_with_fake_api(tmp_path, monkeypatch, capsys):
    assert parse_github_url("https://github.com/octocat/hello-world/tree/main/src").canonical_url == "https://github.com/octocat/hello-world"
    assert parse_github_url("https://github.com/octocat/hello-world/issues/42").canonical_url == "https://github.com/octocat/hello-world/issues/42"
    assert parse_github_url("https://github.com/octocat/hello-world/pull/7").canonical_url == "https://github.com/octocat/hello-world/pull/7"
    assert parse_github_url("https://github.com/settings/tokens") is None

    readme_b64 = base64.b64encode(
        b"# Hello World\n\nA sample repository with enough README text to summarise cleanly.\n"
    ).decode("ascii")

    def fake_api(endpoint):
        if endpoint == "repos/octocat/hello-world":
            return {
                "full_name": "octocat/hello-world",
                "description": "Demo repo for testing connectors",
                "language": "Python",
                "topics": ["llm", "local"],
                "pushed_at": "2026-11-10T10:00:00Z",
            }
        if endpoint == "repos/octocat/hello-world/readme":
            return {"encoding": "base64", "content": readme_b64}
        if endpoint == "repos/octocat/hello-world/issues/42":
            return {
                "title": "Add connector registry",
                "body": "We should expose a clean connector contract for open-source users and agents.",
                "state": "open",
                "labels": [{"name": "enhancement"}],
                "updated_at": "2026-11-15T12:00:00Z",
            }
        return None

    monkeypatch.setattr(importers_cli, "MAKE_GITHUB_CLIENT", lambda: fake_api)

    history = tmp_path / "history.jsonl"
    write_jsonl(
        [
            HistoryRecord(
                url="https://github.com/octocat/hello-world/blob/main/app.py",
                title="app.py", browser="chrome",
                visit_times=(NOW,), session_ids=("chrome-0001",), dwell_seconds=(120,),
            ),
            HistoryRecord(
                url="https://github.com/octocat/hello-world/issues/42",
                title="Issue 42", browser="chrome",
                visit_times=(NOW,), session_ids=("chrome-0001",), dwell_seconds=(120,),
            ),
        ],
        history,
    )
    captures_dir = tmp_path / "captures"
    assert main([
        "import", "--github",
        "--history", str(history),
        "--captures-dir", str(captures_dir),
        "--review-dir", str(tmp_path / "missing_review"),
        "--json",
    ]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out == {"connector": "github", "dry_run": False, "targets_found": 2, "imported": 2, "failed": 0}

    repo_cap = load_capture("https://github.com/octocat/hello-world", captures_dir)
    assert repo_cap is not None
    assert repo_cap.kind == "software"
    assert "Demo repo for testing connectors" in (repo_cap.text or "")

    issue_cap = load_capture("https://github.com/octocat/hello-world/issues/42", captures_dir)
    assert issue_cap is not None
    assert issue_cap.kind == "discussion"
    assert "clean connector contract" in (issue_cap.text or "")


def test_list_connectors_and_stdin_jsonl_ingest_with_json_status(tmp_path, monkeypatch, capsys):
    assert main(["import", "--list", "--json"]) == 0
    listed = json.loads(capsys.readouterr().out)
    ids = {c["id"] for c in listed["connectors"]}
    assert {"extension", "folder", "chatgpt", "claude", "goodreads", "github", "agent-ingest"} <= ids

    stdin_lines = "\n".join([
        json.dumps({
            "url": "https://docs.example.com/from-agent",
            "title": "Agent Pushed Doc",
            "text": "Document pushed over stdin by an external personal assistant agent. " * 3,
            "source": "agent:notion",
        }),
        json.dumps({
            "url": "https://mybank.example.com/secret",
            "title": "Bank",
            "text": "Should be blocked by privacy filter. " * 4,
            "source": "agent:bank",
        }),
    ]) + "\n"
    monkeypatch.setattr("sys.stdin", io.StringIO(stdin_lines))

    captures_dir = tmp_path / "captures"
    assert main(["capture", "--import-jsonl", "-", "--captures-dir", str(captures_dir), "--json"]) == 0
    ingest = json.loads(capsys.readouterr().out)
    assert ingest == {"source": "stdin", "stored": 1, "blocked": 1, "skipped": 0}

    assert main(["capture", "--status", "--captures-dir", str(captures_dir), "--json"]) == 0
    status = json.loads(capsys.readouterr().out)
    assert status["total"] == 1
    assert status["sources"] == {"agent:notion": 1}
    assert len(load_captures(captures_dir)) == 1
