"""Collapse sessionised visits into one record per URL, and describe the result."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime
from typing import Sequence

from personalised_agents.config import ExtractConfig
from personalised_agents.extract.records import HistoryRecord, Visit
from personalised_agents.extract.sessions import SessionedVisit, assign_sessions


@dataclass(frozen=True)
class BrowserSummary:
    browser: str
    visit_count: int
    url_count: int
    first_visit: datetime | None
    last_visit: datetime | None


def aggregate(visits: Sequence[Visit], config: ExtractConfig) -> list[HistoryRecord]:
    sessioned = assign_sessions(
        visits,
        gap_minutes=config.session_gap_minutes,
        max_dwell_seconds=config.max_dwell_seconds,
        default_dwell_seconds=config.default_dwell_seconds,
    )

    grouped: "OrderedDict[tuple[str, str], list[SessionedVisit]]" = OrderedDict()
    for item in sessioned:
        grouped.setdefault((item.visit.browser, item.visit.url), []).append(item)

    records = []
    for (browser, url), items in grouped.items():
        items.sort(key=lambda i: i.visit.visited_at)
        titles = [i.visit.title for i in items if i.visit.title]
        records.append(
            HistoryRecord(
                url=url,
                title=titles[-1] if titles else "",
                browser=browser,
                visit_times=tuple(i.visit.visited_at for i in items),
                session_ids=tuple(i.session_id for i in items),
                dwell_seconds=tuple(i.dwell_seconds for i in items),
            )
        )

    records.sort(key=lambda r: (r.visit_times[0], r.browser, r.url))
    return records


def summarise(records: Sequence[HistoryRecord]) -> list[BrowserSummary]:
    by_browser: dict[str, list[HistoryRecord]] = {}
    for record in records:
        by_browser.setdefault(record.browser, []).append(record)

    summaries = []
    for browser in sorted(by_browser):
        group = by_browser[browser]
        times = [t for record in group for t in record.visit_times]
        summaries.append(
            BrowserSummary(
                browser=browser,
                visit_count=len(times),
                url_count=len(group),
                first_visit=min(times) if times else None,
                last_visit=max(times) if times else None,
            )
        )
    return summaries


def format_summary(summaries: Sequence[BrowserSummary]) -> str:
    if not summaries:
        return "No history found."

    def day(value: datetime | None) -> str:
        return value.date().isoformat() if value else "-"

    lines = [f"{'browser':<10} {'urls':>8} {'visits':>8}  range"]
    for summary in summaries:
        lines.append(
            f"{summary.browser:<10} {summary.url_count:>8} {summary.visit_count:>8}"
            f"  {day(summary.first_visit)} → {day(summary.last_visit)}"
        )
    return "\n".join(lines)
