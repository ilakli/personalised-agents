"""Shared builders and scripted stand-ins for the evaluate tests. No network,
no real data: corpora are written into tmp_path with docs.example.com URLs."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

from personalised_agents.curate.store import Decision, append_decision
from personalised_agents.enrich.clusters import Cluster, write_clusters
from personalised_agents.enrich.fetch import PageRecord, write_page
from personalised_agents.enrich.intent import IntentRecord, write_intent
from personalised_agents.evaluate.backends import GenResult
from personalised_agents.evaluate.evalset import EvalItem, Evalset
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


def make_evalset(items, *, narrative="A frozen narrative.", sha="e" * 64) -> Evalset:
    return Evalset(
        sha256=sha, frozen_at="2026-10-23T00:00:00Z", holdout_fraction=0.1,
        global_narrative=narrative,
        items=tuple(
            EvalItem(id=item_id, family=family, prompt=prompt, sources=tuple(sources), clusters=())
            for item_id, family, prompt, sources in items
        ),
    )


class FakeGenerator:
    """Scripted Generator (and context manager). Answers
    "<label>[+lora] answer to <question>"; `ignore_adapter` drops the +lora
    marker, imitating an adapter that silently does nothing. `fail_on_call`
    raises RuntimeError and `interrupt_on_call` KeyboardInterrupt on that
    1-based call; keys in `errors` come back as error results."""

    def __init__(self, label="vllm", *, fail_on_call=None, interrupt_on_call=None,
                 errors=(), ignore_adapter=False):
        self.label = label
        self.fail_on_call = fail_on_call
        self.interrupt_on_call = interrupt_on_call
        self.errors = set(errors)
        self.ignore_adapter = ignore_adapter
        self.calls = []
        self.entered = 0
        self.exited = 0

    def __enter__(self):
        self.entered += 1
        return self

    def __exit__(self, *exc):
        self.exited += 1
        return False

    def generate(self, requests):
        self.calls.append(list(requests))
        if len(self.calls) == self.interrupt_on_call:
            raise KeyboardInterrupt
        if len(self.calls) == self.fail_on_call:
            raise RuntimeError("container crashed")
        results = []
        for request in requests:
            if request.key in self.errors:
                results.append(GenResult(request.key, "", False, error="boom"))
                continue
            marker = "+lora" if request.adapter and not self.ignore_adapter else ""
            question = request.messages[-1]["content"]
            results.append(GenResult(request.key, f"{self.label}{marker} answer to {question}", False))
        return results


class FakeBatchClient:
    """Scripted ResumableBatchClient. Drafting requests get a question
    ("Question for <id>?"); battles get `verdict` (default: Answer 1 on every
    dimension, so the two orders disagree and reconcile to ties);
    yes/no checks (confabulation, restraint) get false. `interrupt_wait` raises
    KeyboardInterrupt from the next wait, once."""

    def __init__(self, *, verdict=None, interrupt_wait=False):
        self.verdict = verdict or {"accurate": "1", "fits_you": "1", "helpful": "1",
                                   "overall": "1", "reason": "r"}
        self.interrupt_wait = interrupt_wait
        self.submitted = []
        self._batches = {}

    def submit(self, requests):
        batch_id = f"msgbatch_{len(self.submitted) + 1}"
        self.submitted.append(requests)
        self._batches[batch_id] = requests
        return batch_id

    def wait(self, batch_id):
        if self.interrupt_wait:
            self.interrupt_wait = False
            raise KeyboardInterrupt
        texts = {}
        for request in self._batches.get(batch_id, []):
            custom_id = request["custom_id"]
            if custom_id.startswith("b-"):
                texts[custom_id] = json.dumps(self.verdict)
            elif custom_id.startswith("s-"):
                texts[custom_id] = json.dumps({"side": "1"})
            elif custom_id.startswith("c-"):
                content = request["params"]["messages"][0]["content"]
                key = "personal_details" if '"personal_details"' in content else "claims_recall"
                texts[custom_id] = json.dumps({key: False})
            else:
                texts[custom_id] = json.dumps({"prompt": f"Question for {custom_id}?"})
        return texts
