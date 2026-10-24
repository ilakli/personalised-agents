"""Shared builders and scripted stand-ins for the evaluate tests. No network,
no real data: corpora are written into tmp_path with docs.example.com URLs."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from personalised_agents.curate.store import Decision, append_decision
from personalised_agents.enrich.clusters import Cluster, write_clusters
from personalised_agents.enrich.fetch import PageRecord, write_page
from personalised_agents.enrich.intent import IntentRecord, write_intent
from personalised_agents.evaluate.sources import EvalInputs


def page(url: str, title: str = "T", summary: str = "S") -> PageRecord:
    return PageRecord(
        url=url, title=title, domain="docs.example.com", text="body", status="ok",
        fetched_at="2026-09-01T00:00:00+00:00", visit_count=1,
        total_dwell_seconds=60, score=100, summary=summary,
    )


def make_inputs(**overrides) -> EvalInputs:
    base = EvalInputs(
        train_pages=(),
        heldout_pages=(),
        page_cluster={},
        cluster_labels={},
        active_clusters=(),
        profile="# Browsing profile\n",
        cluster_narratives={},
        global_narrative="Reviewed global narrative.",
    )
    return replace(base, **overrides)


def write_corpus(
    root: Path,
    *,
    clusters: dict[int, list[PageRecord]],
    labels: dict[int, str],
    narratives: dict[int, str],
    global_narrative: str | None,
    inactive: tuple[int, ...] = (),
) -> tuple[Path, Path]:
    corpus = root / "corpus"
    decisions = root / "decisions.jsonl"
    for members in clusters.values():
        for member in members:
            write_page(member, corpus / "pages")
    (corpus / "profile.md").write_text("# Browsing profile\nReads widely.\n", encoding="utf-8")
    write_clusters(
        [
            Cluster(cid, labels[cid], tuple(p.page_id for p in members), ("docs.example.com",), len(members))
            for cid, members in clusters.items()
        ],
        corpus / "clusters.json",
    )
    records = [
        IntentRecord(
            intent_id=f"intent-{cid}", kind="cluster", cluster_id=cid, label=labels[cid],
            active=cid not in inactive, since="2026-06", stage="exploring",
            narrative=text, evidence_tags=(),
        )
        for cid, text in narratives.items()
    ]
    if global_narrative is not None:
        records.append(IntentRecord(
            intent_id="intent-global", kind="global", cluster_id=None, label="",
            active=True, since="", stage="", narrative=global_narrative, evidence_tags=(),
        ))
    write_intent(records, corpus / "intent.jsonl")
    for record in records:
        append_decision(decisions, Decision(
            item_id=record.intent_id, mode="intent", verdict="keep",
            ts="2026-09-01T00:00:00+00:00",
        ))
    return corpus, decisions
