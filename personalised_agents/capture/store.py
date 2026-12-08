"""Local capture store for pages captured in the live browser or imported from
official exports. Pure stdlib storage under data/captures/, keyed by the same
16-hex page_id hash as PageRecord so enrich can look up captures in O(1)."""

from __future__ import annotations

import hashlib
import json
import os
import secrets
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable
from urllib.parse import urlsplit, urlunsplit

MIN_CAPTURE_TEXT = 50
MAX_CAPTURE_TEXT = 50_000
DESCRIPTIVE_KEYS = ("description", "creator", "genre", "keywords")
VALID_KINDS = frozenset({
    "book", "video", "movie", "tv", "music", "podcast", "product", "recipe",
    "software", "course", "event", "article", "discussion", "profile", "page",
})


@dataclass(frozen=True)
class CapturedPage:
    url: str
    title: str
    domain: str
    text: str | None
    kind: str = "page"
    metadata: dict[str, Any] = field(default_factory=dict, hash=False)
    canonical_url: str | None = None
    captured_at: str = ""
    dwell_seconds: int = 0
    source: str = "extension"

    @property
    def page_id(self) -> str:
        return capture_page_id(self.url)


@dataclass(frozen=True)
class ImportSummary:
    stored: int
    blocked: int
    skipped: int


def capture_page_id(url: str) -> str:
    return hashlib.sha256(url.encode("utf-8")).hexdigest()[:16]


def clean_url(url: str) -> str | None:
    if not isinstance(url, str):
        return None
    parts = urlsplit(url.strip())
    if parts.scheme not in ("http", "https") or not parts.netloc:
        return None
    return urlunsplit(parts._replace(fragment=""))


def normalize_capture(raw: dict[str, Any], *, now: datetime | None = None) -> CapturedPage | None:
    """Validate and normalize an incoming capture dict. Returns None when the
    payload has an invalid URL or contains neither readable text nor descriptive metadata."""
    if not isinstance(raw, dict):
        return None
    url = clean_url(raw.get("url", ""))
    if not url:
        return None
    domain = (urlsplit(url).hostname or "").lower()
    if not domain:
        return None

    title_raw = raw.get("title")
    title = " ".join(title_raw.split())[:500] if isinstance(title_raw, str) else ""

    text_raw = raw.get("text")
    text: str | None = None
    if isinstance(text_raw, str):
        cleaned = text_raw.strip()
        if len(cleaned) >= MIN_CAPTURE_TEXT:
            text = cleaned[:MAX_CAPTURE_TEXT]

    meta_raw = raw.get("metadata")
    metadata: dict[str, Any] = {}
    if isinstance(meta_raw, dict):
        for k, v in meta_raw.items():
            if isinstance(k, str) and v:
                metadata[k] = v

    has_meta = any(metadata.get(k) for k in DESCRIPTIVE_KEYS)
    if not text and not has_meta:
        return None

    kind_raw = raw.get("kind")
    kind = kind_raw if isinstance(kind_raw, str) and kind_raw in VALID_KINDS else "page"

    canonical = clean_url(raw.get("canonical_url", "")) if raw.get("canonical_url") else None

    captured_at_raw = raw.get("captured_at")
    if isinstance(captured_at_raw, str) and captured_at_raw.strip():
        captured_at = captured_at_raw.strip()
    else:
        captured_at = (now or datetime.now(timezone.utc)).isoformat()

    dwell_raw = raw.get("dwell_seconds", 0)
    try:
        dwell = max(0, int(dwell_raw))
    except (TypeError, ValueError):
        dwell = 0

    source_raw = raw.get("source")
    source = source_raw.strip()[:64] if isinstance(source_raw, str) and source_raw.strip() else "extension"

    return CapturedPage(
        url=url,
        title=title,
        domain=domain,
        text=text,
        kind=kind,
        metadata=metadata,
        canonical_url=canonical,
        captured_at=captured_at,
        dwell_seconds=dwell,
        source=source,
    )


def _merge_captures(existing: CapturedPage, incoming: CapturedPage) -> CapturedPage:
    """Keep the richer text while accumulating dwell time and filling missing metadata."""
    existing_len = len(existing.text or "")
    incoming_len = len(incoming.text or "")
    best_text = incoming.text if incoming_len > existing_len else existing.text
    merged_meta = dict(existing.metadata)
    for k, v in incoming.metadata.items():
        if v and k not in merged_meta:
            merged_meta[k] = v
    best_kind = incoming.kind if existing.kind == "page" and incoming.kind != "page" else existing.kind
    return replace(
        incoming if incoming_len >= existing_len else existing,
        title=incoming.title or existing.title,
        text=best_text,
        kind=best_kind,
        metadata=merged_meta,
        canonical_url=incoming.canonical_url or existing.canonical_url,
        captured_at=max(existing.captured_at, incoming.captured_at),
        dwell_seconds=existing.dwell_seconds + incoming.dwell_seconds,
    )


def save_capture(capture: CapturedPage, captures_dir: str | Path) -> tuple[bool, Path]:
    captures_dir = Path(captures_dir)
    captures_dir.mkdir(parents=True, exist_ok=True)
    path = captures_dir / f"{capture.page_id}.json"

    final = capture
    if path.exists():
        existing = _read_capture_file(path)
        if existing and existing.url == capture.url:
            final = _merge_captures(existing, capture)

    tmp = captures_dir / f".{capture.page_id}.{os.getpid()}.tmp"
    tmp.write_text(json.dumps(asdict(final), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    return True, path


def _read_capture_file(path: Path) -> CapturedPage | None:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return CapturedPage(**raw)
    except (OSError, ValueError, TypeError):
        return None


def load_capture(url: str, captures_dir: str | Path) -> CapturedPage | None:
    """Look up one captured page by URL (tries exact URL, then fragment-stripped)."""
    captures_dir = Path(captures_dir)
    if not captures_dir.exists():
        return None
    candidates = [url]
    stripped = clean_url(url)
    if stripped and stripped != url:
        candidates.append(stripped)
    for candidate in candidates:
        path = captures_dir / f"{capture_page_id(candidate)}.json"
        if path.exists():
            cap = _read_capture_file(path)
            if cap and (cap.url == candidate or cap.url == stripped):
                return cap
    return None


def load_captures(captures_dir: str | Path) -> dict[str, CapturedPage]:
    captures_dir = Path(captures_dir)
    if not captures_dir.exists():
        return {}
    out: dict[str, CapturedPage] = {}
    for path in sorted(captures_dir.glob("*.json")):
        cap = _read_capture_file(path)
        if cap:
            out[cap.url] = cap
    return out


def count_captures(captures_dir: str | Path) -> int:
    captures_dir = Path(captures_dir)
    if not captures_dir.exists():
        return 0
    return sum(1 for _ in captures_dir.glob("*.json"))


def import_jsonl_lines(
    lines: Iterable[str],
    captures_dir: str | Path,
    *,
    is_blocked: Callable[[str], bool] | None = None,
    now: datetime | None = None,
) -> ImportSummary:
    stored = blocked = skipped = 0
    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            raw = json.loads(line)
        except ValueError:
            skipped += 1
            continue
        url = clean_url(raw.get("url", "")) if isinstance(raw, dict) else None
        if url and is_blocked and is_blocked(url):
            blocked += 1
            continue
        cap = normalize_capture(raw, now=now)
        if cap is None:
            skipped += 1
            continue
        save_capture(cap, captures_dir)
        stored += 1
    return ImportSummary(stored=stored, blocked=blocked, skipped=skipped)


def import_jsonl(
    jsonl_path: str | Path,
    captures_dir: str | Path,
    *,
    is_blocked: Callable[[str], bool] | None = None,
    now: datetime | None = None,
) -> ImportSummary:
    with Path(jsonl_path).open("r", encoding="utf-8") as handle:
        return import_jsonl_lines(handle, captures_dir, is_blocked=is_blocked, now=now)


def ensure_token(token_path: str | Path) -> str:
    """Return the local capture token, generating a 0600 secret if missing."""
    token_path = Path(token_path)
    if token_path.exists():
        existing = token_path.read_text(encoding="utf-8").strip()
        if existing:
            return existing
    token_path.parent.mkdir(parents=True, exist_ok=True)
    token = secrets.token_urlsafe(32)
    fd = os.open(token_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.write(fd, (token + "\n").encode("utf-8"))
    finally:
        os.close(fd)
    return token
