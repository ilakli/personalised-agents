"""The intent validator: every sentence tagged, every tag from the reply's own
evidence list, and the scrubbing floor — no digit-bearing token that is not a
date or a number the evidence bundle can account for (no prices, no addresses,
no invented counts). Human edits are NOT re-validated (spec §2)."""

from __future__ import annotations

import re
from datetime import date

from personalised_agents.enrich.intent import STAGES

DATE_TOKEN = re.compile(r"^(19|20)\d{2}(-\d{2}(-\d{2})?)?$")
SINCE_FORMAT = re.compile(r"^\d{4}-\d{2}$")
TAG_IN_TEXT = re.compile(r"\[([^\]]*)\]")
SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")
STRIP_CHARS = "[](),.;:!?%\"'"


def is_date_token(token: str) -> bool:
    return bool(DATE_TOKEN.match(token))


def digit_tokens(text: str) -> set[str]:
    out = set()
    for raw in text.split():
        token = raw.strip(STRIP_CHARS).lower()
        if token and any(ch.isdigit() for ch in token):
            out.add(token)
    return out


def number_allowed(token: str, allowed: set[str]) -> bool:
    """Unit and ordinal suffixes (s, h, min, 1st, 2nd, etc.) are judged on
    their numeric core as well as whole. Magnitude suffixes (k, m, b) are never
    stripped — they must match explicit allowed forms like `41k`."""
    unit_suffixes = {"s", "sec", "secs", "min", "mins", "h", "hr", "hrs", "x", "d", "st", "nd", "rd", "th"}
    match = re.match(r"^(?P<core>.*?)(?P<suffix>[a-z]+)$", token)
    if match and match.group("suffix") in unit_suffixes:
        candidates = {token, match.group("core")}
    else:
        candidates = {token}
    return any(
        candidate in allowed or is_date_token(candidate)
        for candidate in candidates
        if candidate
    )


def _span_days(first: str, last: str) -> int | None:
    try:
        return (date.fromisoformat(last) - date.fromisoformat(first)).days
    except ValueError:
        return None


def allowed_numbers(bundle: dict) -> set[str]:
    if bundle.get("kind") == "global":
        allowed: set[str] = set()
        for narrative in bundle.get("narratives", []):
            allowed |= digit_tokens(narrative)
        return allowed

    allowed = set()
    ints = {k: v for k, v in bundle.items() if isinstance(v, int) and not isinstance(v, bool)}
    for key, n in ints.items():
        allowed.add(str(n))
        if n >= 1000:
            allowed.add(f"{n // 1000}k")
            allowed.add(f"{n / 1000:.1f}k")
        if key.startswith("dwell_"):
            allowed.add(str(n // 60))
            allowed.add(str(n // 3600))
    allowed.add(str(bundle.get("visit_share_permille", 0) // 10))
    allowed.add(str(len(bundle.get("pages", []))))
    allowed.add(str(len(bundle.get("trails", []))))
    days = _span_days(bundle.get("first_seen", ""), bundle.get("last_seen", ""))
    if days is not None:
        for unit in (1, 7, 30, 365):
            allowed.add(str(days // unit))
    for page in bundle.get("pages", []):
        allowed |= digit_tokens(f"{page.get('title', '')} {page.get('summary', '')}")
    for trail in bundle.get("trails", []):
        allowed |= digit_tokens(" ".join(trail))
    return allowed


def validate_intent(fields: dict, bundle: dict, *, max_sentences: int = 6) -> list[str]:
    problems: list[str] = []
    if not isinstance(fields.get("active"), bool):
        problems.append("bad-active")
    if not isinstance(fields.get("since"), str) or not SINCE_FORMAT.match(fields["since"]):
        problems.append("bad-since")
    if fields.get("stage") not in STAGES:
        problems.append("bad-stage")
    tags = fields.get("evidence_tags")
    if not isinstance(tags, list) or not tags or not all(isinstance(t, str) and t.strip() for t in tags):
        problems.append("bad-tags")
        tags = []
    narrative = str(fields.get("narrative", "")).strip()

    sentences = [s for s in SENTENCE_SPLIT.split(narrative) if s.strip()]
    if not 3 <= len(sentences) <= max_sentences:
        problems.append("sentence-count")
    if any(not TAG_IN_TEXT.search(s) for s in sentences):
        problems.append("untagged-sentence")
    known = {t.strip() for t in tags}
    if any(tag.strip() not in known for tag in TAG_IN_TEXT.findall(narrative)):
        problems.append("unknown-tag")

    allowed = allowed_numbers(bundle)
    for token in digit_tokens(narrative + " " + " ".join(tags)):
        if not number_allowed(token, allowed):
            problems.append("bad-number")
            break
    return problems
