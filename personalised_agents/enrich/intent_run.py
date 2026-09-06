"""Orchestration for `enrich --intent`: bundles -> Claude -> validated records.
Unchanged bundles reuse their existing record (same id, verdict carried
forward). The global record is generated only once every cluster record has
been reviewed, from the kept/edited narratives — so it needs a second run."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Sequence

from personalised_agents.config import EnrichConfig
from personalised_agents.curate.store import load_effective_decisions
from personalised_agents.enrich.clusters import load_clusters
from personalised_agents.enrich.intent import (
    IntentRecord,
    cluster_bundle,
    effective_narratives,
    global_bundle,
    intent_id,
    read_intent,
    undecided_intent,
    write_intent,
)
from personalised_agents.enrich.intent_prompts import (
    build_cluster_requests,
    build_global_request,
    parse_intent_reply,
)
from personalised_agents.enrich.intent_validate import validate_intent
from personalised_agents.extract.records import HistoryRecord
from personalised_agents.synthesize.inputs import load_bundle


@dataclass(frozen=True)
class IntentRunResult:
    cluster_total: int
    cluster_new: int
    cluster_reused: int
    cluster_failed: int
    global_status: str  # generated | reused | awaiting-review | no-narratives | failed
    undecided: int


def _record_from_reply(
    text: str, bundle: dict, *, kind: str, label: str, max_sentences: int
) -> tuple[IntentRecord | None, list[str]]:
    """Returns (record, problems). Exactly one of them is truthy."""
    try:
        fields = parse_intent_reply(text)
    except ValueError as error:
        return None, [f"parse: {error}"]
    problems = validate_intent(fields, bundle, max_sentences=max_sentences)
    if problems:
        return None, problems
    record = IntentRecord(
        intent_id=intent_id(bundle),
        kind=kind,
        cluster_id=bundle.get("cluster_id") if kind == "cluster" else None,
        label=label,
        active=fields["active"],
        since=fields["since"],
        stage=fields["stage"],
        narrative=str(fields["narrative"]).strip(),
        evidence_tags=tuple(str(t) for t in fields["evidence_tags"]),
    )
    return record, []


def generate_intent(
    *,
    corpus_dir: Path,
    decisions_path: Path,
    records: Sequence[HistoryRecord],
    client,
    enrich: EnrichConfig,
    holdout_fraction: float,
    now: datetime,
) -> IntentRunResult:
    intent_path = corpus_dir / "intent.jsonl"
    rejects_path = corpus_dir / "intent_rejects.jsonl"
    clusters = load_clusters(corpus_dir / "clusters.json")
    bundle = load_bundle(corpus_dir, decisions_path, holdout_fraction=holdout_fraction)
    pages_by_id = {p.page_id: p for p in bundle.pages}

    records_by_url: dict[str, list[HistoryRecord]] = {}
    for record in records:
        records_by_url.setdefault(record.url, []).append(record)
    total_visits = sum(r.visit_count for r in records)

    bundles = []
    for cluster in clusters:
        if not any(pid in pages_by_id for pid in cluster.page_ids):
            continue
        bundles.append(
            cluster_bundle(
                cluster, pages_by_id, bundle.trails, records_by_url,
                now=now, total_visits=total_visits,
                recent_days=enrich.recent_days, min_visits=enrich.min_trend_visits,
            )
        )

    existing = {r.intent_id: r for r in read_intent(intent_path)}
    ids = {b["cluster_id"]: intent_id(b) for b in bundles}
    todo = [b for b in bundles if ids[b["cluster_id"]] not in existing]
    texts = client.run(build_cluster_requests(todo, model=enrich.intent_model)) if todo else {}

    rejects_path.parent.mkdir(parents=True, exist_ok=True)
    cluster_records: list[IntentRecord] = []
    failed = 0
    global_record: IntentRecord | None = None
    with rejects_path.open("w", encoding="utf-8") as rejects:
        for b in bundles:
            cid = b["cluster_id"]
            if ids[cid] in existing:
                cluster_records.append(existing[ids[cid]])
                continue
            record, problems = _record_from_reply(
                texts.get(f"intent-cluster-{cid}", ""), b,
                kind="cluster", label=b["label"], max_sentences=6,
            )
            if record is None:
                failed += 1
                rejects.write(json.dumps({"custom_id": f"intent-cluster-{cid}", "problems": problems}) + "\n")
                continue
            cluster_records.append(record)

        decisions = load_effective_decisions(decisions_path)
        undecided = undecided_intent(cluster_records, decisions)
        if undecided or failed:
            status = "awaiting-review"
        else:
            effective = effective_narratives(cluster_records, decisions)
            narratives = [effective[cid] for cid in sorted(k for k in effective if k is not None)]
            if not narratives:
                status = "no-narratives"
            else:
                gb = global_bundle(narratives)
                gid = intent_id(gb)
                if gid in existing:
                    global_record, status = existing[gid], "reused"
                else:
                    reply = client.run([build_global_request(narratives, model=enrich.intent_model)])
                    global_record, problems = _record_from_reply(
                        reply.get("intent-global", ""), gb,
                        kind="global", label="Right now", max_sentences=5,
                    )
                    status = "generated" if global_record else "failed"
                    if problems:
                        rejects.write(json.dumps({"custom_id": "intent-global", "problems": problems}) + "\n")

    out = sorted(cluster_records, key=lambda r: r.cluster_id or 0)
    if global_record is not None:
        out.append(global_record)
    write_intent(out, intent_path)
    new = len(todo) - failed
    return IntentRunResult(
        cluster_total=len(cluster_records),
        cluster_new=new,
        cluster_reused=len(cluster_records) - new,
        cluster_failed=failed,
        global_status=status,
        undecided=len(undecided),
    )
