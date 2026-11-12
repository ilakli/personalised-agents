"""Builders for pipeline tests: a config whose every path is under a temp
root, a Snapshot with preset facts, and small file writers. No network,
no real data."""

from __future__ import annotations

import json
import os
from pathlib import Path

from personalised_agents.config import load_config
from personalised_agents.curate.store import Decision
from personalised_agents.enrich.intent import IntentRecord
from personalised_agents.pipeline.actions import KEY_ENV
from personalised_agents.pipeline.snapshot import Snapshot


def make_config(root: Path):
    data = root / "data"

    def q(name: str) -> str:
        return json.dumps(str(data / name))

    path = root / "config.yaml"
    path.write_text(
        "extract:\n"
        f"  output_path: {q('history.jsonl')}\n"
        "enrich:\n"
        f"  decisions_path: {q('decisions.jsonl')}\n"
        f"  review_dir: {q('review')}\n"
        f"  corpus_dir: {q('corpus')}\n"
        "synthesize:\n"
        f"  candidates_path: {q('sft_candidates.jsonl')}\n"
        f"  rejects_path: {q('synth_rejects.jsonl')}\n"
        f"  holdout_path: {q('holdout.json')}\n"
        f"  dataset_path: {q('sft_dataset.jsonl')}\n"
        f"  preferences_path: {q('preferences.jsonl')}\n"
        "taste:\n"
        f"  dir: {q('taste')}\n"
        "train:\n"
        f"  models_path: {q('models.json')}\n"
        f"  models_dir: {q('models')}\n"
        "evaluate:\n"
        f"  eval_dir: {q('eval')}\n",
        encoding="utf-8",
    )
    return load_config(path)


def snap(config, root: Path, *, keys=("anthropic",), **facts) -> Snapshot:
    environ = {KEY_ENV[name]: "set" for name in keys}
    return Snapshot(config, environ=environ, home=root, facts=facts)


def write_lines(path: Path, n: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps({"i": i}) + "\n" for i in range(n)), encoding="utf-8")


def write_domains(config, domains) -> None:
    path = Path(config.enrich.review_dir) / "candidate_domains.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "generated_at": "2026-10-24T00:00:00+00:00",
        "domains": [{"domain": d, "visit_count": 1, "url_count": 1} for d in domains],
    }), encoding="utf-8")


def touch_later(path: Path, seconds: float = 10) -> None:
    when = path.stat().st_mtime + seconds
    os.utime(path, (when, when))


def cluster_record(cid: int) -> IntentRecord:
    return IntentRecord(
        intent_id=f"intent-{cid}", kind="cluster", cluster_id=cid, label=f"Label {cid}",
        active=True, since="2026-06", stage="exploring",
        narrative=f"You read about topic {cid} [tag {cid}].", evidence_tags=(f"tag {cid}",),
    )


def global_record(intent_id: str) -> IntentRecord:
    return IntentRecord(
        intent_id=intent_id, kind="global", cluster_id=None, label="Right now",
        active=True, since="2026-06", stage="exploring",
        narrative="You are settling in [tag 0].", evidence_tags=("tag 0",),
    )


def decision(item_id: str, verdict: str, mode: str = "intent") -> Decision:
    return Decision(item_id=item_id, mode=mode, verdict=verdict, ts="2026-10-24T00:00:00+00:00")
