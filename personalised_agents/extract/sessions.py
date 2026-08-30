"""Group visits into sessions. A session is the 'trail': a run of visits with
no gap longer than the threshold, which is what makes co-visitation meaningful.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Sequence

from personalised_agents.extract.records import Visit


@dataclass(frozen=True)
class SessionedVisit:
    visit: Visit
    session_id: str
    dwell_seconds: int


def assign_sessions(
    visits: Sequence[Visit],
    *,
    gap_minutes: int = 30,
    max_dwell_seconds: int = 1800,
    default_dwell_seconds: int = 60,
) -> list[SessionedVisit]:
    by_browser: dict[str, list[Visit]] = defaultdict(list)
    for visit in visits:
        by_browser[visit.browser].append(visit)

    gap_seconds = gap_minutes * 60
    result: list[SessionedVisit] = []

    for browser, browser_visits in by_browser.items():
        ordered = sorted(browser_visits, key=lambda v: v.visited_at)
        index = 0
        for position, visit in enumerate(ordered):
            following = ordered[position + 1] if position + 1 < len(ordered) else None
            delta = (
                (following.visited_at - visit.visited_at).total_seconds()
                if following is not None
                else None
            )
            if position == 0 or delta_from_previous(ordered, position) > gap_seconds:
                index += 1
            in_session = delta is not None and delta <= gap_seconds
            dwell = (
                min(int(delta), max_dwell_seconds)
                if in_session
                else default_dwell_seconds
            )
            result.append(
                SessionedVisit(
                    visit=visit,
                    session_id=f"{browser}-{index:04d}",
                    dwell_seconds=dwell,
                )
            )

    result.sort(key=lambda s: (s.visit.visited_at, s.visit.browser))
    return result


def delta_from_previous(ordered: Sequence[Visit], position: int) -> float:
    previous = ordered[position - 1]
    return (ordered[position].visited_at - previous.visited_at).total_seconds()
