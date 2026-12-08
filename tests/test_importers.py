import json
import zipfile
from datetime import datetime, timezone

from personalised_agents.capture.store import load_capture, load_captures
from personalised_agents.cli import main


def _chatgpt_sample():
    return [
        {
            "id": "conv-abc-123",
            "title": "Choosing a LoRA rank",
            "create_time": 1765000000,
            "update_time": 1765000500,
            "current_node": "n3",
            "mapping": {
                "root": {"id": "root", "parent": None, "message": None},
                "n1": {
                    "id": "n1",
                    "parent": "root",
                    "message": {
                        "author": {"role": "system"},
                        "content": {"parts": ["Hidden system prompt"]},
                    },
                },
                "n2": {
                    "id": "n2",
                    "parent": "n1",
                    "message": {
                        "author": {"role": "user"},
                        "content": {"parts": ["Should I use LoRA r=16 or r=32 on a 4B model with 3000 examples?"]},
                    },
                },
                "n3": {
                    "id": "n3",
                    "parent": "n2",
                    "message": {
                        "author": {"role": "assistant"},
                        "content": {"parts": ["With 3000 SFT examples, r=16 and alpha=32 is a strong default to avoid overfitting."]},
                    },
                },
                "abandoned_branch": {
                    "id": "abandoned_branch",
                    "parent": "n1",
                    "message": {
                        "author": {"role": "user"},
                        "content": {"parts": ["Abandoned branch text should not appear."]},
                    },
                },
            },
        },
        {
            "id": "conv-old",
            "title": "Old chat",
            "create_time": 1700000000,
            "update_time": 1700000100,
            "current_node": "m1",
            "mapping": {
                "m1": {
                    "id": "m1",
                    "parent": None,
                    "message": {
                        "author": {"role": "user"},
                        "content": {"parts": ["Very old conversation from years ago about unrelated things."]},
                    },
                },
            },
        },
    ]


def _claude_sample():
    return [
        {
            "uuid": "uuid-claude-999",
            "name": "Local eval harness design",
            "created_at": "2026-11-20T10:00:00Z",
            "updated_at": "2026-11-20T10:15:00Z",
            "chat_messages": [
                {
                    "sender": "human",
                    "content": [{"type": "text", "text": "How should I split holdout pages so eval stays uncontaminated?"}],
                },
                {
                    "sender": "assistant",
                    "content": [
                        {"type": "thinking", "thinking": "Internal chain of thought to skip."},
                        {"type": "text", "text": "Hash the stable page_id deterministically so re-runs preserve the exact holdout split."},
                    ],
                },
            ],
        },
        {
            "uuid": "uuid-empty",
            "name": "Empty",
            "created_at": "2026-11-21T10:00:00Z",
            "updated_at": "2026-11-21T10:00:00Z",
            "chat_messages": [],
        },
    ]


def test_import_chatgpt_zip_walks_active_branch_and_respects_since(tmp_path, capsys):
    zip_path = tmp_path / "chatgpt-export.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("conversations.json", json.dumps(_chatgpt_sample()))

    captures_dir = tmp_path / "captures"
    code = main([
        "import", "--chatgpt", str(zip_path),
        "--captures-dir", str(captures_dir),
        "--since", "2025-01-01",
    ])
    assert code == 0
    out = capsys.readouterr().out
    assert "Imported 1 of 2 chatgpt conversations" in out

    cap = load_capture("https://chatgpt.com/c/conv-abc-123", captures_dir)
    assert cap is not None
    assert cap.kind == "discussion"
    assert cap.source == "chatgpt"
    assert cap.title == "Choosing a LoRA rank"
    assert "LoRA r=16" in (cap.text or "")
    assert "Abandoned branch" not in (cap.text or "")
    assert "Hidden system prompt" not in (cap.text or "")


def test_import_claude_json_skips_thinking_blocks_and_supports_dry_run(tmp_path, capsys):
    json_path = tmp_path / "conversations.json"
    json_path.write_text(json.dumps(_claude_sample()), encoding="utf-8")
    captures_dir = tmp_path / "captures"

    # Dry run writes nothing
    assert main([
        "import", "--claude", str(json_path),
        "--captures-dir", str(captures_dir), "--dry-run",
    ]) == 0
    assert "[dry-run] Imported 1 of 2 claude conversations" in capsys.readouterr().out
    assert load_captures(captures_dir) == {}

    # Real run writes capture under canonical claude.ai URL
    assert main([
        "import", "--claude", str(json_path),
        "--captures-dir", str(captures_dir),
    ]) == 0
    cap = load_capture("https://claude.ai/chat/uuid-claude-999", captures_dir)
    assert cap is not None
    assert cap.source == "claude"
    assert "deterministic" in (cap.text or "") or "Hash the stable page_id" in (cap.text or "")
    assert "Internal chain of thought" not in (cap.text or "")


def test_import_goodreads_csv_parses_books_and_skips_private_notes(tmp_path, capsys):
    csv_path = tmp_path / "goodreads.csv"
    csv_path.write_text(
        "Book Id,Title,Author,Additional Authors,My Rating,Original Publication Year,Date Read,Date Added,Bookshelves,Exclusive Shelf,My Review,Private Notes\n"
        '12345,"Designing Data-Intensive Applications","Martin Kleppmann","",5,2017,2026/05/10,2026/01/01,"engineering, read",read,"Loved the replication chapter.<br/>Very clear.","Secret private note"\n'
        '67890,"Unread Backlog Book","Someone","",0,2024,,2026/06/01,"to-read",to-read,"",""\n',
        encoding="utf-8",
    )
    captures_dir = tmp_path / "captures"

    assert main([
        "import", "--goodreads", str(csv_path),
        "--captures-dir", str(captures_dir),
        "--shelf", "read",
    ]) == 0
    out = capsys.readouterr().out
    assert "Imported 1 of 2 Goodreads books" in out

    cap = load_capture("https://www.goodreads.com/book/show/12345", captures_dir)
    assert cap is not None
    assert cap.kind == "book"
    assert cap.source == "goodreads"
    assert cap.metadata["rating"] == 5
    assert "Loved the replication chapter." in (cap.text or "")
    assert "Secret private note" not in (cap.text or "")
    assert load_capture("https://www.goodreads.com/book/show/67890", captures_dir) is None

