"""The normalized history record and its JSONL representation.

`visit_times`, `session_ids` and `dwell_seconds` are index-aligned: element i of
each describes the same visit. Downstream stages rely on this invariant to
reconstruct trails.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable


@dataclass(frozen=True)
class Visit:
    url: str
    title: str
    visited_at: datetime
    browser: str


@dataclass(frozen=True)
class HistoryRecord:
    url: str
    title: str
    browser: str
    visit_times: tuple[datetime, ...]
    session_ids: tuple[str, ...]
    dwell_seconds: tuple[int, ...]

    def __post_init__(self) -> None:
        lengths = {
            len(self.visit_times),
            len(self.session_ids),
            len(self.dwell_seconds),
        }
        if len(lengths) != 1:
            raise ValueError(
                "visit_times, session_ids and dwell_seconds must be "
                f"index-aligned; got lengths {sorted(lengths)}"
            )

    @property
    def visit_count(self) -> int:
        return len(self.visit_times)

    @property
    def total_dwell_seconds(self) -> int:
        return sum(self.dwell_seconds)

    def to_dict(self) -> dict[str, Any]:
        return {
            "url": self.url,
            "title": self.title,
            "browser": self.browser,
            "visit_times": [t.isoformat() for t in self.visit_times],
            "session_ids": list(self.session_ids),
            "dwell_seconds": list(self.dwell_seconds),
            "visit_count": self.visit_count,
            "total_dwell_seconds": self.total_dwell_seconds,
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "HistoryRecord":
        return cls(
            url=payload["url"],
            title=payload["title"],
            browser=payload["browser"],
            visit_times=tuple(
                datetime.fromisoformat(t) for t in payload["visit_times"]
            ),
            session_ids=tuple(payload["session_ids"]),
            dwell_seconds=tuple(payload["dwell_seconds"]),
        )


def write_jsonl(records: Iterable[HistoryRecord], path: str | Path) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")
            written += 1
    return written


def read_jsonl(path: str | Path) -> list[HistoryRecord]:
    records = []
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(HistoryRecord.from_dict(json.loads(line)))
    return records
