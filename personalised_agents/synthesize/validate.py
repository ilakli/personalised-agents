"""The grounding validator: the model must never be trained to hallucinate a
fake history. Hard failures are dropped from the candidate set entirely; soft
flags route the candidate to human review in the curate app."""

from __future__ import annotations

import re
from typing import Sequence
from urllib.parse import urlsplit, urlunsplit

from personalised_agents.enrich.fetch import PageRecord

HARD = ("bad-shape", "unknown-grounding", "foreign-url", "no-grounding")
SOFT = ("no-title-overlap", "short-answer")

URL_PATTERN = re.compile(r"https?://[^\s)\"'<>]+", re.IGNORECASE)


def _normalize_url(url: str) -> str:
    """Normalize URL by lowercasing scheme and netloc (host), preserving path case."""
    url_clean = url.rstrip(".,;").rstrip("/")
    parts = urlsplit(url_clean)
    normalized = urlunsplit((
        parts.scheme.lower() if parts.scheme else "",
        parts.netloc.lower() if parts.netloc else "",
        parts.path,
        parts.query,
        parts.fragment,
    ))
    return normalized


def _shape_ok(messages: Sequence[dict]) -> bool:
    if len(messages) < 2:
        return False
    for index, message in enumerate(messages):
        expected = "user" if index % 2 == 0 else "assistant"
        if message.get("role") != expected or not str(message.get("content", "")).strip():
            return False
    return messages[-1]["role"] == "assistant"


def validate_example(
    example_type: str,
    messages: Sequence[dict],
    grounding: Sequence[str],
    pages_by_id: dict[str, PageRecord],
) -> tuple[list[str], list[str]]:
    hard: list[str] = []
    flags: list[str] = []

    if not _shape_ok(messages):
        hard.append("bad-shape")
    if example_type == "generic":
        return hard, flags

    if not grounding:
        hard.append("no-grounding")
    unknown = [g for g in grounding if g not in pages_by_id]
    if unknown:
        hard.append("unknown-grounding")
    if hard:
        return hard, flags

    grounded_urls = {_normalize_url(pages_by_id[g].url) for g in grounding}
    all_text = " ".join(str(m.get("content", "")) for m in messages)
    for raw_url in URL_PATTERN.findall(all_text):
        if _normalize_url(raw_url) not in grounded_urls:
            hard.append("foreign-url")
            break
    if hard:
        return hard, flags

    assistant_text = str(messages[-1].get("content", ""))
    if example_type in ("recall", "absorption"):
        title_words = {
            word.lower()
            for g in grounding
            for word in re.findall(r"[A-Za-z]{5,}", pages_by_id[g].title)
        }
        lowered = assistant_text.lower()
        if title_words and not any(word in lowered for word in title_words):
            flags.append("no-title-overlap")
    if len(assistant_text) < 200:
        flags.append("short-answer")
    return hard, flags
