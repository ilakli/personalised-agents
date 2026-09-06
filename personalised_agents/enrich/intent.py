"""Intent records: grounded narratives of WHY the user reads a cluster.

Evidence bundles are assembled locally from existing artifacts and are the
identity basis of each record (intent_id = sha256 of the bundle), so an
unchanged bundle carries its review verdict forward and changed evidence
surfaces the narrative for re-review. This module is pure: no network, and
it must not import from the synthesize package (the CLI wires them).
"""

from __future__ import annotations

import json
import re
import statistics
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Mapping, Sequence

from personalised_agents.curate.store import Decision, item_id
from personalised_agents.enrich.clusters import Cluster
from personalised_agents.enrich.fetch import PageRecord
from personalised_agents.extract.records import HistoryRecord

STAGES = ("exploring", "evaluating", "deciding", "maintaining", "dormant")
TAG_PATTERN = re.compile(r"\s*\[[^\]]*\]")


@dataclass(frozen=True)
class IntentRecord:
    intent_id: str
    kind: str  # "cluster" | "global"
    cluster_id: int | None
    label: str
    active: bool
    since: str
    stage: str
    narrative: str
    evidence_tags: tuple[str, ...]


def _trend(
    visit_times: Sequence[datetime], *, now: datetime, recent_days: int, min_visits: int
) -> str:
    if not visit_times:
        return "steady"
    boundary = now - timedelta(days=recent_days)
    recent = sum(1 for t in visit_times if t >= boundary)
    older = len(visit_times) - recent
    older_days = max((boundary - min(visit_times)).days, 1)
    recent_rate = recent / recent_days
    older_rate = older / older_days
    if recent >= min_visits and recent_rate > 2 * older_rate:
        return "rising"
    if older >= min_visits and older_rate > 2 * recent_rate:
        return "fading"
    return "steady"


def cluster_bundle(
    cluster: Cluster,
    pages_by_id: Mapping[str, PageRecord],
    trails: Sequence[dict],
    records_by_url: Mapping[str, Sequence[HistoryRecord]],
    *,
    now: datetime,
    total_visits: int,
    recent_days: int,
    min_visits: int,
    max_pages: int = 15,
    max_trails: int = 5,
) -> dict:
    members = [pages_by_id[pid] for pid in cluster.page_ids if pid in pages_by_id]
    members.sort(key=lambda p: (-p.score, p.url))
    member_urls = {p.url for p in members}

    trail_titles: list[list[str]] = []
    for trail in trails:
        entries = trail.get("pages", [])
        if any(e.get("url") in member_urls for e in entries):
            trail_titles.append([e.get("title") or e.get("url", "") for e in entries][:8])
        if len(trail_titles) == max_trails:
            break

    visit_times: list[datetime] = []
    dwells: list[int] = []
    for url in member_urls:
        for record in records_by_url.get(url, ()):
            visit_times.extend(record.visit_times)
            dwells.extend(record.dwell_seconds)

    visit_count = len(visit_times)
    share = round(1000 * visit_count / total_visits) if total_visits else 0
    return {
        "kind": "cluster",
        "cluster_id": cluster.cluster_id,
        "label": cluster.label,
        "pages": [{"title": p.title, "summary": p.summary or ""} for p in members[:max_pages]],
        "trails": trail_titles,
        "visit_count": visit_count,
        "visit_share_permille": share,
        "dwell_total_seconds": sum(dwells),
        "dwell_median_seconds": int(statistics.median(dwells)) if dwells else 0,
        "dwell_max_seconds": max(dwells) if dwells else 0,
        "first_seen": min(visit_times).date().isoformat() if visit_times else "",
        "last_seen": max(visit_times).date().isoformat() if visit_times else "",
        "trend": _trend(visit_times, now=now, recent_days=recent_days, min_visits=min_visits),
    }


def global_bundle(narratives: Sequence[str]) -> dict:
    return {"kind": "global", "narratives": list(narratives)}


def intent_id(bundle: dict) -> str:
    return item_id({"type": "intent", "bundle": bundle})


def strip_tags(text: str) -> str:
    return re.sub(r"\s{2,}", " ", TAG_PATTERN.sub("", text)).strip()


def write_intent(records: Sequence[IntentRecord], path: str | Path) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            payload = asdict(record)
            payload["evidence_tags"] = list(record.evidence_tags)
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
    return len(records)


def read_intent(path: str | Path) -> list[IntentRecord]:
    path = Path(path)
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        raw = json.loads(line)
        out.append(
            IntentRecord(
                intent_id=raw["intent_id"],
                kind=raw["kind"],
                cluster_id=raw.get("cluster_id"),
                label=raw.get("label", ""),
                active=bool(raw.get("active", True)),
                since=raw.get("since", ""),
                stage=raw.get("stage", ""),
                narrative=raw["narrative"],
                evidence_tags=tuple(raw.get("evidence_tags", [])),
            )
        )
    return out


def _intent_decision(record: IntentRecord, decisions: Mapping[str, Decision]) -> Decision | None:
    decision = decisions.get(record.intent_id)
    if decision is None or decision.mode != "intent":
        return None
    return decision


def effective_narratives(
    records: Sequence[IntentRecord], decisions: Mapping[str, Decision]
) -> dict[int | None, str]:
    """cluster_id -> narrative the user kept or edited (None = global).
    Rejected and undecided records contribute nothing, anywhere."""
    out: dict[int | None, str] = {}
    for record in records:
        decision = _intent_decision(record, decisions)
        if decision is None:
            continue
        key = None if record.kind == "global" else record.cluster_id
        if decision.verdict == "keep":
            out[key] = record.narrative
        elif decision.verdict == "edit":
            text = str((decision.payload or {}).get("narrative", "")).strip()
            if text:
                out[key] = text
    return out


def undecided_intent(
    records: Sequence[IntentRecord], decisions: Mapping[str, Decision]
) -> list[IntentRecord]:
    return [r for r in records if _intent_decision(r, decisions) is None]
