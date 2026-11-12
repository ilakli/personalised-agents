"""Synthetic end-to-end: corpus -> synthesize -> review decision -> export.
No network: batch client and generic fetcher are faked at the CLI seams."""

import json

import pytest

import personalised_agents.synthesize.cli as synth_cli
from personalised_agents.cli import main
from personalised_agents.curate.store import Decision, append_decision
from personalised_agents.enrich.fetch import PageRecord, write_page
from personalised_agents.synthesize.candidates import read_candidates

GOOD = json.dumps({
    "messages": [
        {"role": "user", "content": "what did I read about guides?"},
        {"role": "assistant", "content": "You read the page titled Guide; it covered setup and usage in depth. " * 4},
    ]
})


@pytest.fixture
def world(tmp_path, monkeypatch):
    corpus = tmp_path / "corpus"
    for i in range(30):
        write_page(
            PageRecord(
                url=f"https://docs.example.com/{i}", title="Guide", domain="docs.example.com",
                text="body " * 50, status="ok", fetched_at="t", visit_count=1,
                total_dwell_seconds=60, score=100 - i, summary="About the guide.",
            ),
            corpus / "pages",
        )
    (corpus / "profile.md").write_text("# Browsing profile\n", encoding="utf-8")

    from personalised_agents.curate.store import Decision, append_decision
    from personalised_agents.enrich.clusters import Cluster, write_clusters
    from personalised_agents.enrich.fetch import load_pages
    from personalised_agents.enrich.intent import IntentRecord, write_intent

    ids = tuple(p.page_id for p in load_pages(corpus / "pages"))
    write_clusters([Cluster(cluster_id=0, label="Guides", page_ids=ids, top_domains=("docs.example.com",), size=len(ids))], corpus / "clusters.json")
    record = IntentRecord(intent_id="7" * 64, kind="cluster", cluster_id=0, label="Guides", active=True,
                          since="2026-06", stage="exploring", narrative="You keep reading guides [repeat visits].",
                          evidence_tags=("repeat visits",))
    write_intent([record], corpus / "intent.jsonl")
    append_decision(tmp_path / "decisions.jsonl", Decision(item_id=record.intent_id, mode="intent", verdict="keep", ts="t"))

    class FakeBatch:
        def run(self, requests):
            return {r["custom_id"]: GOOD for r in requests}

    monkeypatch.setattr(synth_cli, "make_batch_client", lambda config: FakeBatch())
    monkeypatch.setattr(
        synth_cli, "FETCH_GENERIC",
        lambda url: json.dumps({"instruction": "Q?", "context": "", "response": "A."}),
    )
    config = tmp_path / "config.yaml"
    config.write_text(
        "synthesize:\n  total_examples: 10\n  holdout_fraction: 0.1\n"
        f"  generic_cache_path: {tmp_path / 'dolly-cache.jsonl'}\n"
        f"taste:\n  dir: {tmp_path / 'taste'}\n"
    )
    return {"tmp": tmp_path, "corpus": corpus, "config": config}


def test_full_synthetic_pipeline(world, capsys):
    tmp, corpus, config = world["tmp"], world["corpus"], world["config"]
    common = ["--config", str(config), "--corpus-dir", str(corpus),
              "--decisions", str(tmp / "decisions.jsonl")]

    assert main(["synthesize", *common,
                 "--out", str(tmp / "cands.jsonl"),
                 "--rejects", str(tmp / "rejects.jsonl"),
                 "--holdout", str(tmp / "holdout.json")]) == 0
    candidates = read_candidates(tmp / "cands.jsonl")
    assert candidates
    assert any(c.example_type == "honesty" for c in candidates)

    flagged = [c for c in candidates if c.flags]
    if flagged:  # reject one flagged candidate through the store, like the app would
        append_decision(tmp / "decisions.jsonl", Decision(
            item_id=flagged[0].candidate_id, mode="examples", verdict="reject",
            ts="2026-09-01T00:00:00+00:00", reason="generic",
        ))

    assert main(["export", *common,
                 "--candidates", str(tmp / "cands.jsonl"),
                 "--dataset", str(tmp / "sft_dataset.jsonl"),
                 "--preferences", str(tmp / "preferences.jsonl")]) == 0

    dataset = [json.loads(l) for l in (tmp / "sft_dataset.jsonl").read_text().splitlines()]
    assert dataset and all(set(d) == {"messages"} for d in dataset)
    if flagged:
        prefs = [json.loads(l) for l in (tmp / "preferences.jsonl").read_text().splitlines()]
        assert prefs[0]["rejected"]
