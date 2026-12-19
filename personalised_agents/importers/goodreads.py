"""Importer for official Goodreads library CSV exports (`goodreads_library_export.csv`).

Each book is stored as a local CapturedPage under its canonical Goodreads URL
(`https://www.goodreads.com/book/show/<Book Id>`), matching browser history
URLs and preserving shelf, personal rating, dates, and public review text
(skipping Private Notes by default)."""

from __future__ import annotations

import csv
import html
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from personalised_agents.capture.store import CapturedPage, normalize_capture, save_capture

_HTML_TAG_RE = re.compile(r"<[^>]+>")


@dataclass(frozen=True)
class GoodreadsImportResult:
    total: int
    imported: int
    skipped: int
    by_shelf: dict[str, int]


def _clean_review(raw: str) -> str:
    if not raw:
        return ""
    text = re.sub(r"<br\s*/?>", "\n", raw, flags=re.IGNORECASE)
    text = _HTML_TAG_RE.sub("", text)
    return html.unescape(text).strip()


def _parse_gr_date(raw: str) -> datetime | None:
    s = (raw or "").strip()
    if not s:
        return None
    for fmt in ("%Y/%m/%d", "%Y-%m-%d"):
        try:
            return datetime.strptime(s, fmt).replace(tzinfo=timezone.utc)
        except ValueError:
            continue
    return None


def _dwell_for_book(shelf: str, rating: int, has_review: bool) -> int:
    if shelf == "currently-reading":
        base = 600
    elif shelf == "read":
        base = 900 if rating >= 4 else 450
    else:
        base = 120
    return base + (300 if has_review else 0)


def parse_goodreads_csv(
    path: str | Path,
    *,
    shelves: tuple[str, ...] = (),
) -> tuple[list[CapturedPage], GoodreadsImportResult]:
    wanted_shelves = {s.strip().lower() for s in shelves if s.strip()}
    captures: list[CapturedPage] = []
    by_shelf: dict[str, int] = {}
    total = 0
    skipped = 0

    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            total += 1
            book_id = (row.get("Book Id") or "").strip()
            title = (row.get("Title") or "").strip()
            author = (row.get("Author") or "").strip()
            if not book_id or not title:
                skipped += 1
                continue

            shelf = (row.get("Exclusive Shelf") or "read").strip().lower() or "read"
            if wanted_shelves and shelf not in wanted_shelves:
                skipped += 1
                continue

            additional = [
                a.strip() for a in (row.get("Additional Authors") or "").split(",") if a.strip()
            ]
            creators = [a for a in [author, *additional] if a]
            try:
                rating = int((row.get("My Rating") or "0").strip() or "0")
            except ValueError:
                rating = 0

            pub_year = (row.get("Original Publication Year") or row.get("Year Published") or "").strip()
            date_read = (row.get("Date Read") or "").strip()
            date_added = (row.get("Date Added") or "").strip()
            custom_shelves = [
                s.strip()
                for s in (row.get("Bookshelves") or "").split(",")
                if s.strip() and s.strip().lower() != shelf
            ]
            review = _clean_review(row.get("My Review") or "")

            lines = [f"Book: {title}"]
            if creators:
                lines.append(f"Author: {', '.join(creators)}")
            if pub_year:
                lines.append(f"Published: {pub_year}")
            lines.append(f"Shelf: {shelf}")
            if rating > 0:
                lines.append(f"My rating: {rating}/5")
            if date_read:
                lines.append(f"Date read: {date_read}")
            elif date_added:
                lines.append(f"Date added: {date_added}")
            if custom_shelves:
                lines.append(f"Tags: {', '.join(custom_shelves)}")
            if review:
                lines.append(f"\nMy review:\n{review}")
            text = "\n".join(lines)

            dt = _parse_gr_date(date_read) or _parse_gr_date(date_added)
            url = f"https://www.goodreads.com/book/show/{book_id}"
            metadata: dict[str, Any] = {
                "name": title,
                "creator": creators,
                "site": "Goodreads",
                "shelf": shelf,
            }
            if pub_year:
                metadata["published"] = pub_year
            if custom_shelves:
                metadata["keywords"] = custom_shelves
            if rating > 0:
                metadata["rating"] = rating
            metadata["description"] = (
                f"{title} by {', '.join(creators)} ({shelf}"
                + (f", rated {rating}/5" if rating > 0 else "")
                + ")."
            )

            cap = normalize_capture(
                {
                    "url": url,
                    "title": f"{title} by {author} | Goodreads" if author else f"{title} | Goodreads",
                    "text": text,
                    "kind": "book",
                    "metadata": metadata,
                    "canonical_url": url,
                    "captured_at": (dt or datetime.now(timezone.utc)).isoformat(),
                    "dwell_seconds": _dwell_for_book(shelf, rating, bool(review)),
                    "source": "goodreads",
                }
            )
            if cap is None:
                skipped += 1
                continue
            captures.append(cap)
            by_shelf[shelf] = by_shelf.get(shelf, 0) + 1

    return captures, GoodreadsImportResult(
        total=total,
        imported=len(captures),
        skipped=skipped,
        by_shelf=by_shelf,
    )


def import_goodreads_csv(
    path: str | Path,
    captures_dir: str | Path,
    *,
    shelves: tuple[str, ...] = (),
    dry_run: bool = False,
) -> GoodreadsImportResult:
    captures, result = parse_goodreads_csv(path, shelves=shelves)
    if not dry_run:
        for cap in captures:
            save_capture(cap, captures_dir)
    return result
