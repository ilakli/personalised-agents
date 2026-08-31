"""Render corpus/profile.md — the human-readable (and arm-3 systemprompt)
summary of the corpus."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Sequence

from personalised_agents.enrich.clusters import Cluster
from personalised_agents.enrich.trends import Trend


@dataclass(frozen=True)
class CorpusStats:
    page_count: int
    domain_count: int
    first_visit: str
    last_visit: str


def render_profile(
    clusters: Sequence[Cluster],
    trends: Sequence[Trend],
    stats: CorpusStats,
    generated_at: datetime,
) -> str:
    lines = [
        "# Browsing profile",
        "",
        f"Generated {generated_at.date().isoformat()} from {stats.page_count} pages "
        f"across {stats.domain_count} domains "
        f"({stats.first_visit} to {stats.last_visit}).",
        "",
        "## Interests",
        "",
    ]
    for cluster in clusters:
        domains = ", ".join(cluster.top_domains)
        lines.append(f"- **{cluster.label}** — {cluster.size} pages ({domains})")

    rising = [t for t in trends if t.direction == "rising"]
    fading = [t for t in trends if t.direction == "fading"]
    if rising:
        lines += ["", "## Rising", ""]
        lines += [
            f"- {t.domain} — {t.recent_visits} visits in the recent window"
            for t in rising
        ]
    if fading:
        lines += ["", "## Fading", ""]
        lines += [
            f"- {t.domain} — {t.older_visits} visits, mostly in the past"
            for t in fading
        ]
    return "\n".join(lines) + "\n"


def write_profile(text: str, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
