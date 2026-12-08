"""Importers for official ChatGPT and Claude data exports (.zip or conversations.json).

Each imported conversation is stored as a local CapturedPage in data/captures/
under its canonical web URL (`https://chatgpt.com/c/<id>` or
`https://claude.ai/chat/<uuid>`), so `enrich --confirmed` both backfills
matching title-only URLs from browser history and includes mobile/other-device
conversations once the domain is kept in curate."""

from __future__ import annotations

import json
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from personalised_agents.capture.store import CapturedPage, normalize_capture, save_capture


@dataclass(frozen=True)
class ChatImportResult:
    source: str
    total: int
    imported: int
    skipped_empty: int
    skipped_before_since: int


def _load_conversations_json(path: Path) -> list[dict[str, Any]]:
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path, "r") as zf:
            candidates = [
                name for name in zf.namelist()
                if Path(name).name == "conversations.json" and not name.startswith("__MACOSX/")
            ]
            if not candidates:
                raise ValueError(f"No conversations.json found inside {path}")
            raw = json.loads(zf.read(candidates[0]).decode("utf-8"))
    else:
        raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(f"Expected a JSON list of conversations in {path}")
    return [item for item in raw if isinstance(item, dict)]


def _parse_iso_or_epoch(value: Any) -> datetime | None:
    if isinstance(value, (int, float)) and value > 0:
        return datetime.fromtimestamp(value, tz=timezone.utc)
    if isinstance(value, str) and value.strip():
        try:
            dt = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
            return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
        except ValueError:
            return None
    return None


def _chatgpt_messages(conv: dict[str, Any]) -> list[tuple[str, str]]:
    mapping = conv.get("mapping")
    if not isinstance(mapping, dict) or not mapping:
        return []

    ordered_nodes: list[dict[str, Any]] = []
    current = conv.get("current_node")
    if isinstance(current, str) and current in mapping:
        seen: set[str] = set()
        node_id: str | None = current
        while node_id and node_id in mapping and node_id not in seen:
            seen.add(node_id)
            node = mapping[node_id]
            if isinstance(node, dict):
                ordered_nodes.append(node)
                parent = node.get("parent")
                node_id = parent if isinstance(parent, str) else None
            else:
                break
        ordered_nodes.reverse()
    else:
        ordered_nodes = sorted(
            (n for n in mapping.values() if isinstance(n, dict)),
            key=lambda n: ((n.get("message") or {}).get("create_time") or 0),
        )

    turns: list[tuple[str, str]] = []
    for node in ordered_nodes:
        msg = node.get("message")
        if not isinstance(msg, dict):
            continue
        meta = msg.get("metadata")
        if isinstance(meta, dict) and meta.get("is_visually_hidden_from_conversation"):
            continue
        role = ((msg.get("author") or {}).get("role") or "").lower()
        if role not in ("user", "assistant"):
            continue
        content = msg.get("content") or {}
        parts = content.get("parts") if isinstance(content, dict) else None
        if not isinstance(parts, list):
            continue
        chunks = []
        for part in parts:
            if isinstance(part, str) and part.strip():
                chunks.append(part.strip())
            elif isinstance(part, dict) and isinstance(part.get("text"), str) and part["text"].strip():
                chunks.append(part["text"].strip())
        text = "\n".join(chunks).strip()
        if text:
            turns.append(("User" if role == "user" else "Assistant", text))
    return turns


def _claude_messages(conv: dict[str, Any]) -> list[tuple[str, str]]:
    messages = conv.get("chat_messages")
    if not isinstance(messages, list):
        return []
    turns: list[tuple[str, str]] = []
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        sender = (msg.get("sender") or "").lower()
        if sender not in ("human", "assistant"):
            continue
        text = ""
        if isinstance(msg.get("content"), list):
            chunks = [
                block["text"].strip()
                for block in msg["content"]
                if isinstance(block, dict)
                and block.get("type") == "text"
                and isinstance(block.get("text"), str)
                and block["text"].strip()
            ]
            text = "\n".join(chunks).strip()
        if not text and isinstance(msg.get("text"), str):
            text = msg["text"].strip()
        if text:
            turns.append(("User" if sender == "human" else "Assistant", text))
    return turns


def _format_transcript(title: str, turns: list[tuple[str, str]]) -> str:
    header = f"# {title}\n\n" if title else ""
    body = "\n\n".join(f"{role}: {text}" for role, text in turns)
    return (header + body).strip()


def _build_capture(
    *,
    source: str,
    site: str,
    url: str,
    title: str,
    turns: list[tuple[str, str]],
    updated_at: datetime | None,
) -> CapturedPage | None:
    transcript = _format_transcript(title, turns)
    user_turns = sum(1 for role, _ in turns if role == "User")
    metadata: dict[str, Any] = {
        "site": site,
        "message_count": len(turns),
        "user_turns": user_turns,
    }
    if updated_at:
        metadata["published"] = updated_at.date().isoformat()
    dwell = min(3600, max(60, len(turns) * 45))
    return normalize_capture(
        {
            "url": url,
            "title": title or f"{site} conversation",
            "text": transcript,
            "kind": "discussion",
            "metadata": metadata,
            "canonical_url": url,
            "captured_at": (updated_at or datetime.now(timezone.utc)).isoformat(),
            "dwell_seconds": dwell,
            "source": source,
        }
    )


def parse_chatgpt_export(
    path: str | Path,
    *,
    min_user_turns: int = 1,
    since: datetime | None = None,
) -> tuple[list[CapturedPage], ChatImportResult]:
    conversations = _load_conversations_json(Path(path))
    captures: list[CapturedPage] = []
    skipped_empty = 0
    skipped_since = 0

    for conv in conversations:
        conv_id = str(conv.get("id") or conv.get("conversation_id") or "").strip()
        if not conv_id:
            skipped_empty += 1
            continue
        updated_at = _parse_iso_or_epoch(conv.get("update_time")) or _parse_iso_or_epoch(conv.get("create_time"))
        if since and updated_at and updated_at < since:
            skipped_since += 1
            continue
        turns = _chatgpt_messages(conv)
        user_turns = sum(1 for role, _ in turns if role == "User")
        if user_turns < min_user_turns:
            skipped_empty += 1
            continue
        title = str(conv.get("title") or "").strip()
        cap = _build_capture(
            source="chatgpt",
            site="ChatGPT",
            url=f"https://chatgpt.com/c/{conv_id}",
            title=title,
            turns=turns,
            updated_at=updated_at,
        )
        if cap is None:
            skipped_empty += 1
            continue
        captures.append(cap)

    return captures, ChatImportResult(
        source="chatgpt",
        total=len(conversations),
        imported=len(captures),
        skipped_empty=skipped_empty,
        skipped_before_since=skipped_since,
    )


def parse_claude_export(
    path: str | Path,
    *,
    min_user_turns: int = 1,
    since: datetime | None = None,
) -> tuple[list[CapturedPage], ChatImportResult]:
    conversations = _load_conversations_json(Path(path))
    captures: list[CapturedPage] = []
    skipped_empty = 0
    skipped_since = 0

    for conv in conversations:
        conv_id = str(conv.get("uuid") or conv.get("id") or "").strip()
        if not conv_id:
            skipped_empty += 1
            continue
        updated_at = _parse_iso_or_epoch(conv.get("updated_at")) or _parse_iso_or_epoch(conv.get("created_at"))
        if since and updated_at and updated_at < since:
            skipped_since += 1
            continue
        turns = _claude_messages(conv)
        user_turns = sum(1 for role, _ in turns if role == "User")
        if user_turns < min_user_turns:
            skipped_empty += 1
            continue
        title = str(conv.get("name") or conv.get("title") or "").strip()
        cap = _build_capture(
            source="claude",
            site="Claude",
            url=f"https://claude.ai/chat/{conv_id}",
            title=title,
            turns=turns,
            updated_at=updated_at,
        )
        if cap is None:
            skipped_empty += 1
            continue
        captures.append(cap)

    return captures, ChatImportResult(
        source="claude",
        total=len(conversations),
        imported=len(captures),
        skipped_empty=skipped_empty,
        skipped_before_since=skipped_since,
    )


def import_ai_chats(
    source: str,
    path: str | Path,
    captures_dir: str | Path,
    *,
    min_user_turns: int = 1,
    since: datetime | None = None,
    dry_run: bool = False,
) -> ChatImportResult:
    parser = parse_chatgpt_export if source == "chatgpt" else parse_claude_export
    captures, result = parser(path, min_user_turns=min_user_turns, since=since)
    if not dry_run:
        for cap in captures:
            save_capture(cap, captures_dir)
    return result
