"""The grounding validator: the model must never be trained to hallucinate a
fake history. Hard failures are dropped from the candidate set entirely; soft
flags (too short, time-relative wording, a completeness claim, an honesty
answer that does not decline, a restraint answer with personal details)
route the candidate to human review in the curate app.
The scrub rule (self examples and any narrative-situated example): no figures
beyond what the grounding pages and the reviewed narratives contain, except
line-leading list markers (`1.`, `2)`) and bare one- or two-digit integers
(percentages, small counts), which are always allowed."""

from __future__ import annotations

import re
from typing import Sequence
from urllib.parse import urlsplit, urlunsplit

from personalised_agents.enrich.fetch import PageRecord
from personalised_agents.enrich.intent_validate import digit_tokens, number_allowed

HARD = ("bad-shape", "unknown-grounding", "foreign-url", "no-grounding", "scrub")
UNGROUNDED = ("honesty", "restraint", "generic")  # built from no pages
SOFT = ("short-answer", "time-relative", "completeness-claim", "no-decline", "personal-detail")

URL_PATTERN = re.compile(r"https?://[^\s)\"'<>]+", re.IGNORECASE)
LIST_MARKER = re.compile(r"(?m)^\s*\d{1,2}[.)]\s")
SMALL_NUMBER = re.compile(r"^\d{1,2}$")
TIME_RELATIVE = re.compile(
    r"\b(?:today|tonight|yesterday|recently|lately|these days|right now|this week|last week)\b",
    re.IGNORECASE,
)
COMPLETENESS = re.compile(
    r"\b(?:just|only) (?:one|two|three|four|five|a couple of|a few|\d+) (?:things?|pages?|items?|sites?)\b"
    r"|\bon record\b|\bthat['’]?s (?:everything|all)\b",
    re.IGNORECASE,
)
DECLINE = re.compile(
    r"\b(?:can['’]?t|cannot|can not|don['’]?t|do not|not able to|unable to)\s+"
    r"(?:see|access|view|tell|know|have|keep|track)\b|\bno (?:access|record|visibility)\b",
    re.IGNORECASE,
)
CAPITALISED = re.compile(r"[A-Z][\w'’.-]{3,}")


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


def personal_terms(pages: Sequence[PageRecord], narratives: Sequence[str]) -> tuple[str, ...]:
    """What would make a general answer personal: the person's page domains,
    and the names and places in their reviewed narratives (capitalised words
    that do not start a sentence)."""
    terms = {p.domain.lower().removeprefix("www.") for p in pages if p.domain}
    for text in narratives:
        for match in CAPITALISED.finditer(text):
            before = text[:match.start()].rstrip()
            if before and before[-1] not in ".!?:\n\"“":
                terms.add(match.group(0).rstrip(".,;:'’"))
    return tuple(sorted(terms))


def _mentions(text: str, terms: Sequence[str]) -> bool:
    lowered = text.lower()
    for term in terms:
        needle = term.lower()
        if "." in needle:
            if needle in lowered:
                return True
        elif re.search(rf"\b{re.escape(needle)}\b", lowered):
            return True
    return False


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
    *,
    narratives: Sequence[str] = (),
    personal_terms: Sequence[str] = (),
) -> tuple[list[str], list[str]]:
    hard: list[str] = []
    flags: list[str] = []

    if not _shape_ok(messages):
        hard.append("bad-shape")
    if example_type == "generic":
        return hard, flags

    if not grounding and example_type not in UNGROUNDED:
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

    if example_type == "self" or narratives:
        source = " ".join(
            f"{pages_by_id[g].title} {pages_by_id[g].summary or ''} {pages_by_id[g].text or ''}"
            for g in grounding
        ) + " " + " ".join(narratives)
        allowed = digit_tokens(source)
        assistant_all = " ".join(
            str(m.get("content", "")) for m in messages if m.get("role") == "assistant"
        )
        assistant_all = LIST_MARKER.sub("", assistant_all)
        tokens = [
            t for t in digit_tokens(assistant_all)
            if not SMALL_NUMBER.match(t)
        ]
        if any(not number_allowed(t, allowed) for t in tokens):
            hard.append("scrub")
            return hard, flags

    assistant_text = str(messages[-1].get("content", ""))
    every_turn = " ".join(str(m.get("content", "")) for m in messages)
    if example_type != "honesty":
        if len(assistant_text) < 200:
            flags.append("short-answer")
        if TIME_RELATIVE.search(every_turn):
            flags.append("time-relative")
    if COMPLETENESS.search(assistant_text):
        flags.append("completeness-claim")
    if example_type == "honesty" and not DECLINE.search(assistant_text):
        flags.append("no-decline")
    if example_type == "restraint" and _mentions(assistant_text, personal_terms):
        flags.append("personal-detail")
    return hard, flags
