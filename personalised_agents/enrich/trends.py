"""Rising and fading interests: compare per-domain visit RATES in the recent
window against the older tail, so a 60-day window is not penalised for being
shorter than a two-year history."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Sequence

from personalised_agents.enrich.filtering import domain_of
from personalised_agents.extract.records import HistoryRecord


@dataclass(frozen=True)
class Trend:
    domain: str
    recent_visits: int
    older_visits: int
    recent_rate: float
    older_rate: float
    direction: str


def compute_trends(
    records: Sequence[HistoryRecord],
    *,
    now: datetime,
    recent_days: int = 60,
    min_visits: int = 5,
) -> list[Trend]:
    boundary = now - timedelta(days=recent_days)
    recent: dict[str, int] = {}
    older: dict[str, int] = {}
    first_seen: dict[str, datetime] = {}

    for record in records:
        domain = domain_of(record.url)
        for visited_at in record.visit_times:
            first = first_seen.get(domain)
            if first is None or visited_at < first:
                first_seen[domain] = visited_at
            bucket = recent if visited_at >= boundary else older
            bucket[domain] = bucket.get(domain, 0) + 1

    trends = []
    for domain in set(recent) | set(older):
        recent_visits = recent.get(domain, 0)
        older_visits = older.get(domain, 0)
        older_days = max((boundary - first_seen[domain]).days, 1)
        recent_rate = recent_visits / recent_days
        older_rate = older_visits / older_days
        if recent_visits >= min_visits and recent_rate > 2 * older_rate:
            direction = "rising"
        elif older_visits >= min_visits and older_rate > 2 * recent_rate:
            direction = "fading"
        else:
            continue
        trends.append(
            Trend(
                domain=domain,
                recent_visits=recent_visits,
                older_visits=older_visits,
                recent_rate=round(recent_rate, 4),
                older_rate=round(older_rate, 4),
                direction=direction,
            )
        )

    trends.sort(key=lambda t: (t.direction != "rising", -t.recent_visits, t.domain))
    return trends
