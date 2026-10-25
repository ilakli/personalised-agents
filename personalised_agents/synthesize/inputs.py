"""What synthesis is allowed to see: corpus pages minus page-vetoes minus the
held-out slice reserved for stage-5 evaluation. The holdout is a pure
function of the page id, so re-runs reserve the same pages. Trails are scrubbed
to exclude vetoed and held-out page entries."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

from personalised_agents.curate.store import item_id, load_effective_decisions
from personalised_agents.enrich.clusters import load_clusters
from personalised_agents.enrich.fetch import PageRecord, load_pages
from personalised_agents.enrich.intent import effective_narratives, read_intent, strip_tags
from personalised_agents.extract.records import HistoryRecord


def page_item_id(url: str) -> str:
    return item_id({"type": "page", "url": url})


def _page_id_from_url(url: str) -> str:
    """Compute page_id from URL (matches PageRecord.page_id)."""
    return hashlib.sha256(url.encode("utf-8")).hexdigest()[:16]


def read_trails(path: str | Path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def is_holdout(page_id: str, fraction: float) -> bool:
    if fraction <= 0:
        return False
    return int(page_id, 16) % max(round(1 / fraction), 1) == 0


@dataclass(frozen=True)
class CorpusBundle:
    """Corpus bundle with scrubbed trails.

    pages: tuple of train pages (vetoed and holdout pages excluded)
    holdout_ids: tuple of page_ids reserved for stage-5 evaluation
    profile: user's browsing profile
    trails: browsing trails scrubbed to exclude vetoed and held-out page entries
    page_cluster: page_id -> cluster_id from clusters.json; cluster_labels; cluster_narratives: effective (kept or edited) narratives with evidence tags stripped; global_narrative: same for the global record, or None
    """
    pages: tuple[PageRecord, ...]
    holdout_ids: tuple[str, ...]
    profile: str
    trails: tuple[dict, ...]
    page_cluster: dict[str, int] = field(default_factory=dict)
    cluster_labels: dict[int, str] = field(default_factory=dict)
    cluster_narratives: dict[int, str] = field(default_factory=dict)
    global_narrative: str | None = None


def load_bundle(
    corpus_dir: str | Path,
    decisions_path: str | Path,
    *,
    holdout_fraction: float,
) -> CorpusBundle:
    corpus_dir = Path(corpus_dir)
    decisions = load_effective_decisions(decisions_path)

    # Build veto set for efficient lookup
    veto_set = {
        item_id for item_id, decision in decisions.items()
        if decision.mode == "pages" and decision.verdict == "veto"
    }

    pages = []
    for page in load_pages(corpus_dir / "pages"):
        if page_item_id(page.url) in veto_set:
            continue
        pages.append(page)

    holdout = tuple(p.page_id for p in pages if is_holdout(p.page_id, holdout_fraction))
    holdout_set = set(holdout)
    train = tuple(p for p in pages if p.page_id not in holdout_set)

    # Scrub trails: remove vetoed and holdout page entries
    raw_trails = read_trails(corpus_dir / "trails.jsonl")
    scrubbed_trails = []
    for trail in raw_trails:
        if "pages" not in trail:
            scrubbed_trails.append(trail)
            continue
        filtered_pages = [
            entry for entry in trail["pages"]
            if (page_item_id(entry["url"]) not in veto_set and
                _page_id_from_url(entry["url"]) not in holdout_set)
        ]
        if len(filtered_pages) >= 2:
            scrubbed_trail = trail.copy()
            scrubbed_trail["pages"] = filtered_pages
            scrubbed_trails.append(scrubbed_trail)

    profile_path = corpus_dir / "profile.md"
    profile = profile_path.read_text(encoding="utf-8") if profile_path.exists() else ""

    clusters = load_clusters(corpus_dir / "clusters.json")
    page_cluster = {pid: c.cluster_id for c in clusters for pid in c.page_ids}
    cluster_labels = {c.cluster_id: c.label for c in clusters}
    effective = effective_narratives(read_intent(corpus_dir / "intent.jsonl"), decisions)
    cluster_narratives = {cid: strip_tags(text) for cid, text in effective.items() if cid is not None}
    global_narrative = strip_tags(effective[None]) if None in effective else None

    return CorpusBundle(
        pages=train,
        holdout_ids=holdout,
        profile=profile,
        trails=tuple(scrubbed_trails),
        page_cluster=page_cluster,
        cluster_labels=cluster_labels,
        cluster_narratives=cluster_narratives,
        global_narrative=global_narrative,
    )


def vetoed_page_ids(corpus_dir: str | Path, decisions_path: str | Path) -> set[str]:
    """Page ids (PageRecord.page_id) excluded from a bundle by an explicit
    page veto — for callers that need the veto set without a full bundle,
    e.g. to re-check pre-synthesized candidates at export time."""
    corpus_dir = Path(corpus_dir)
    decisions = load_effective_decisions(decisions_path)
    veto_set = {
        item_id for item_id, decision in decisions.items()
        if decision.mode == "pages" and decision.verdict == "veto"
    }
    return {
        page.page_id
        for page in load_pages(corpus_dir / "pages")
        if page_item_id(page.url) in veto_set
    }


def write_holdout(holdout_ids: Sequence[str], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"page_ids": list(holdout_ids)}, indent=2) + "\n", encoding="utf-8"
    )


def snapshot_month(records: Sequence[HistoryRecord]) -> str | None:
    """The month of the latest visit ('August 2026'): where the model's
    knowledge of the person ends."""
    latest = max((t for record in records for t in record.visit_times), default=None)
    return latest.strftime("%B %Y") if latest else None
