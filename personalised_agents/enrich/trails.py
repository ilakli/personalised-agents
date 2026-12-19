"""Trails: the spec's co-visitation signal. A trail is one session's ordered
walk through at least two distinct pages. Built ONLY from privacy-filtered,
kept-domain records — the CLI guarantees the input."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

from personalised_agents.enrich.search import parse_search_query
from personalised_agents.extract.records import HistoryRecord


@dataclass(frozen=True)
class Trail:
    session_id: str
    browser: str
    started_at: str
    ended_at: str
    pages: tuple[dict, ...]


def build_trails(records: Sequence[HistoryRecord]) -> list[Trail]:
    sessions: dict[str, list[tuple]] = {}
    browsers: dict[str, str] = {}
    for record in records:
        for visited_at, session_id in zip(record.visit_times, record.session_ids):
            sessions.setdefault(session_id, []).append(
                (visited_at, record.url, record.title)
            )
            browsers[session_id] = record.browser

    trails = []
    for session_id, visits in sessions.items():
        if len({url for _, url, _ in visits}) < 2:
            continue
        visits.sort(key=lambda v: v[0])
        trails.append(
            Trail(
                session_id=session_id,
                browser=browsers[session_id],
                started_at=visits[0][0].isoformat(),
                ended_at=visits[-1][0].isoformat(),
                pages=tuple(
                    _trail_entry(url, title, visited_at)
                    for visited_at, url, title in visits
                ),
            )
        )
    trails.sort(key=lambda t: t.started_at)
    return trails


def _trail_entry(url: str, title: str, visited_at) -> dict:
    entry = {"url": url, "title": title, "visited_at": visited_at.isoformat()}
    query = parse_search_query(url)
    if query:
        entry["query"] = query
    return entry


def write_trails(trails: Sequence[Trail], path: str | Path) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for trail in trails:
            payload = asdict(trail)
            payload["pages"] = list(trail.pages)
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
    return len(trails)
