"""Counting words and markdown markup, to score the two measured axes."""

import re

_MARKUP_LINE = re.compile(r"^\s*(#{1,6}\s|[-*+]\s|\d{1,2}[.)]\s|\|)")


def word_count(text: str) -> int:
    return len(text.split())


def markup_count(text: str) -> int:
    lines = sum(1 for line in text.splitlines() if _MARKUP_LINE.match(line))
    return lines + text.count("**") // 2


def measured_side(axis: str, text: str, *, short_max_words: int) -> str | None:
    """The side of a counted axis that `text` is on, or None when it is not clear."""
    if not text.strip():
        return None
    if axis == "length":
        return "short" if word_count(text) <= short_max_words else "detailed"
    if axis == "format":
        markup = markup_count(text)
        if markup >= 2:
            return "structured"
        return "prose" if markup == 0 else None
    return None
