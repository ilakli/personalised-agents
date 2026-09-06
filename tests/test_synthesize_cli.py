import json

import pytest

import personalised_agents.synthesize.cli as synth_cli
from personalised_agents.cli import main
from personalised_agents.config import MissingSecretError
from personalised_agents.enrich.fetch import PageRecord, write_page
from personalised_agents.synthesize.candidates import read_candidates

GOOD = json.dumps({
    "messages": [
        {"role": "user", "content": "what did I read about guides?"},
        {"role": "assistant", "content": "You read the page titled Guide, at length. " * 8},
    ]
})

# Short answer: passes validation but earns the "short-answer" flag.
SHORT = json.dumps({
    "messages": [
        {"role": "user", "content": "what did I read about guides?"},
        {"role": "assistant", "content": "You read the Guide page."},
    ]
})

DOLLY = "\n".join(
    json.dumps({"instruction": f"Q{i}?", "context": "", "response": f"A{i}."})
    for i in range(30)
)


@pytest.fixture
def corpus(tmp_path, monkeypatch):
    corpus_dir = tmp_path / "corpus"
    for i in range(20):
        write_page(
            PageRecord(
                url=f"https://docs.example.com/{i}", title="Guide", domain="docs.example.com",
                text="body " * 100, status="ok", fetched_at="t", visit_count=1,
                total_dwell_seconds=60, score=100 - i, summary="About the guide.",
            ),
            corpus_dir / "pages",
        )
    (corpus_dir / "profile.md").write_text("# Browsing profile\n", encoding="utf-8")

    class FakeBatch:
        def run(self, requests):
            # One junk reply (hard reject), one short reply (soft flag),
            # everything else a good example.
            out = {}
            for request in requests:
                cid = request["custom_id"]
                if cid == "recall-00000":
                    out[cid] = "not json at all"
                elif cid == "absorption-00000":
                    out[cid] = SHORT
                else:
                    out[cid] = GOOD
            return out

    monkeypatch.setattr(synth_cli, "make_batch_client", lambda config: FakeBatch())
    monkeypatch.setattr(synth_cli, "FETCH_GENERIC", lambda url: DOLLY)
    return corpus_dir


def args(tmp_path, corpus_dir, extra=()):
    config = tmp_path / "config.yaml"
    if not config.exists():
        config.write_text(
            "synthesize:\n  total_examples: 20\n  holdout_fraction: 0.1\n"
            f"  generic_cache_path: {tmp_path / 'dolly-cache.jsonl'}\n"
        )
    return [
        "synthesize", "--config", str(config),
        "--corpus-dir", str(corpus_dir),
        "--decisions", str(tmp_path / "decisions.jsonl"),
        "--out", str(tmp_path / "sft_candidates.jsonl"),
        "--rejects", str(tmp_path / "rejects.jsonl"),
        "--holdout", str(tmp_path / "holdout.json"),
        *extra,
    ]


def test_writes_candidates_holdout_and_rejects(tmp_path, corpus, capsys):
    code = main(args(tmp_path, corpus))
    assert code == 0
    candidates = read_candidates(tmp_path / "sft_candidates.jsonl")
    # 20 examples requested -> interest 6, recall 5, curation 4, absorption 3,
    # self 2; no narratives so self is skipped -> 18 requests, 1 junk reject
    # (recall-00000) -> 17, + 2 generic (10% of 20) = 19.
    types = {c.example_type for c in candidates}
    assert "generic" in types and "interest" in types
    assert len(candidates) == 19
    rejects = (tmp_path / "rejects.jsonl").read_text().splitlines()
    assert len(rejects) == 1 and "recall-00000" in rejects[0]
    holdout = json.loads((tmp_path / "holdout.json").read_text())
    assert isinstance(holdout["page_ids"], list)


def test_flags_route_to_review_not_rejects(tmp_path, corpus):
    main(args(tmp_path, corpus))
    candidates = read_candidates(tmp_path / "sft_candidates.jsonl")
    flagged = [c for c in candidates if c.flags]
    assert flagged and all(not c.auto_accept for c in flagged)


def test_missing_key_fails_fast(tmp_path, corpus, monkeypatch, capsys):
    def boom(config):
        raise MissingSecretError("ANTHROPIC_API_KEY is not set.")

    monkeypatch.setattr(synth_cli, "make_batch_client", boom)
    assert main(args(tmp_path, corpus)) == 1
    assert "ANTHROPIC_API_KEY" in capsys.readouterr().err


def test_missing_corpus_errors(tmp_path, corpus, capsys):
    assert main(args(tmp_path, tmp_path / "nope")) == 1
    assert "corpus" in capsys.readouterr().err.lower()
