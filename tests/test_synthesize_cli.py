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
        {"role": "assistant", "content": "You read the Guide page, and it covered the basics."},
    ]
})

DOLLY = "\n".join(
    json.dumps({"instruction": f"Q{i}?", "context": "", "response": f"A{i}."})
    for i in range(30)
)


SEEN: list = []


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
            SEEN.clear()
            SEEN.extend(requests)
            # One junk reply (hard reject), one short reply (soft flag),
            # everything else a good example.
            out = {}
            for request in requests:
                cid = request["custom_id"]
                if cid == "advice-00000":
                    out[cid] = "not json at all"
                elif cid == "decision-00000":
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
            f"taste:\n  dir: {tmp_path / 'taste'}\n"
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
    # 20 examples requested -> advice 8, decision 8, honesty 2, restraint 2 =
    # 20 requests, 1 junk reject (advice-00000) -> 19, + 2 generic (10% of 20) = 21.
    types = {c.example_type for c in candidates}
    assert types == {"advice", "decision", "honesty", "restraint", "generic"}
    assert len(candidates) == 21
    rejects = (tmp_path / "rejects.jsonl").read_text().splitlines()
    assert len(rejects) == 1 and "advice-00000" in rejects[0]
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


from personalised_agents.curate.store import Decision, append_decision
from personalised_agents.enrich.clusters import Cluster, write_clusters
from personalised_agents.enrich.intent import IntentRecord, write_intent


def add_intent(corpus_dir, decisions_path, verdict):
    from personalised_agents.enrich.fetch import load_pages
    ids = tuple(p.page_id for p in load_pages(corpus_dir / "pages"))
    write_clusters([Cluster(cluster_id=0, label="Guides", page_ids=ids, top_domains=("docs.example.com",), size=len(ids))], corpus_dir / "clusters.json")
    record = IntentRecord(intent_id="7" * 64, kind="cluster", cluster_id=0, label="Guides", active=True,
                          since="2026-06", stage="exploring", narrative="You keep reading guides [repeat visits].",
                          evidence_tags=("repeat visits",))
    write_intent([record], corpus_dir / "intent.jsonl")
    if verdict:
        append_decision(decisions_path, Decision(item_id=record.intent_id, mode="intent", verdict=verdict, ts="t"))


def test_undecided_intent_blocks_synthesize(tmp_path, corpus, capsys):
    add_intent(corpus, tmp_path / "decisions.jsonl", verdict=None)
    assert main(args(tmp_path, corpus)) == 1
    err = capsys.readouterr().err
    assert "1 intent record" in err and "intent tab" in err
    assert not (tmp_path / "sft_candidates.jsonl").exists()
    assert not (tmp_path / "holdout.json").exists()


def test_kept_intent_situates_examples_and_announces_fresh_review(tmp_path, corpus, capsys):
    add_intent(corpus, tmp_path / "decisions.jsonl", verdict="keep")
    assert main(args(tmp_path, corpus)) == 0
    assert "fresh review pass" in capsys.readouterr().out


def test_prompts_carry_the_snapshot_month_from_history(tmp_path, corpus, monkeypatch):
    from datetime import datetime, timezone

    from personalised_agents.extract.records import HistoryRecord, write_jsonl

    history = tmp_path / "history.jsonl"
    write_jsonl([HistoryRecord(
        url="https://docs.example.com/0", title="Guide", browser="chrome",
        visit_times=(datetime(2026, 8, 31, tzinfo=timezone.utc),), session_ids=("s",),
        dwell_seconds=(60,),
    )], history)
    (tmp_path / "config.yaml").write_text(
        f"extract:\n  output_path: {json.dumps(str(history))}\n"
        "synthesize:\n  total_examples: 20\n  holdout_fraction: 0.1\n"
        f"  generic_cache_path: {tmp_path / 'dolly-cache.jsonl'}\n"
        f"taste:\n  dir: {tmp_path / 'taste'}\n"
    )
    seen = []

    class Capture:
        def run(self, requests):
            seen.extend(requests)
            return {}

    monkeypatch.setattr(synth_cli, "make_batch_client", lambda config: Capture())
    assert main(args(tmp_path, corpus)) == 0
    advice = [r["params"]["messages"][0]["content"] for r in seen if r["custom_id"].startswith("advice")]
    assert advice and all("ends in August 2026" in text for text in advice)


def test_a_reviewed_style_profile_is_applied(tmp_path, corpus, capsys):
    from personalised_agents.taste.pool import TastePaths
    from personalised_agents.taste.profile import StyleProfile, write_profile

    paths = TastePaths(tmp_path / "taste")
    write_profile(StyleProfile("p" * 64, {"length": "short"}, "- Keep answers short."), paths.profile)
    append_decision(tmp_path / "decisions.jsonl", Decision("p" * 64, "style", "keep", "t"))
    assert main(args(tmp_path, corpus)) == 0
    assert SEEN and all("How this person likes answers" in r["params"]["messages"][0]["content"] for r in SEEN)
    assert "Style profile applied (1 settled axis)" in capsys.readouterr().out
    assert not any("short-answer" in c.flags for c in read_candidates(tmp_path / "sft_candidates.jsonl"))


def test_without_a_reviewed_profile_synthesis_runs_and_says_so(tmp_path, corpus, capsys):
    assert main(args(tmp_path, corpus)) == 0
    assert "No reviewed style profile" in capsys.readouterr().out
    assert not any("How this person likes answers" in r["params"]["messages"][0]["content"] for r in SEEN)
