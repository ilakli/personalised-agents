"""Rank URLs by attention. History records are split per (browser, url), so
visits and dwell are summed per URL across records before scoring — Stage 2
must never rank a page lower because it was read in two browsers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from personalised_agents.enrich.filtering import domain_of
from personalised_agents.extract.records import HistoryRecord


@dataclass(frozen=True)
class UrlScore:
    url: str
    title: str
    domain: str
    visit_count: int
    total_dwell_seconds: int
    score: int


@dataclass(frozen=True)
class DomainStat:
    domain: str
    visit_count: int
    url_count: int


def score_urls(records: Sequence[HistoryRecord]) -> list[UrlScore]:
    by_url: dict[str, list[HistoryRecord]] = {}
    for record in records:
        by_url.setdefault(record.url, []).append(record)

    scores = []
    for url, group in by_url.items():
        visits = sum(r.visit_count for r in group)
        dwell = sum(r.total_dwell_seconds for r in group)
        titles = [r.title for r in group if r.title]
        scores.append(
            UrlScore(
                url=url,
                title=titles[0] if titles else "",
                domain=domain_of(url),
                visit_count=visits,
                total_dwell_seconds=dwell,
                score=visits * dwell,
            )
        )
    scores.sort(key=lambda s: (-s.score, s.url))
    return scores


def domain_stats(records: Sequence[HistoryRecord]) -> list[DomainStat]:
    visits: dict[str, int] = {}
    urls: dict[str, set[str]] = {}
    for record in records:
        domain = domain_of(record.url)
        visits[domain] = visits.get(domain, 0) + record.visit_count
        urls.setdefault(domain, set()).add(record.url)
    stats = [
        DomainStat(domain=d, visit_count=visits[d], url_count=len(urls[d]))
        for d in visits
    ]
    stats.sort(key=lambda s: (-s.visit_count, s.domain))
    return stats
