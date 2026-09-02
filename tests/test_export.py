import json

from personalised_agents.cli import main
from personalised_agents.curate.store import Decision, append_decision
from personalised_agents.enrich.fetch import PageRecord, write_page
from personalised_agents.export.exporter import select
from personalised_agents.synthesize.candidates import make_candidate

LONG = "You read the page titled Guide, and it covered many details. " * 6


def page(page_id_url="https://docs.example.com/a"):
    return PageRecord(
        url=page_id_url, title="Guide", domain="docs.example.com", text="body",
        status="ok", fetched_at="t", visit_count=1, total_dwell_seconds=60,
        score=60, summary="About the guide.",
    )


def msgs(answer=LONG):
    return [
        {"role": "user", "content": "what did I read about guides?"},
        {"role": "assistant", "content": answer},
    ]


PAGE = page()
PAGES = {PAGE.page_id: PAGE}


def cand(flags=(), answer=LONG):
    return make_candidate("recall", msgs(answer), [PAGE.page_id], list(flags))


def decision(candidate, verdict, payload=None, reason=None):
    return Decision(
        item_id=candidate.candidate_id, mode="examples", verdict=verdict,
        ts="2026-09-01T00:00:00+00:00", payload=payload, reason=reason,
    )


def as_map(*decisions):
    return {d.item_id: d for d in decisions}


def test_explicit_keep_and_auto_accept_enter_the_dataset():
    kept = cand()
    auto = cand(answer=LONG + " More.")
    result = select([kept, auto], as_map(decision(kept, "keep")), PAGES)
    assert len(result.dataset) == 2
    assert result.counts["explicit_keep"] == 1
    assert result.counts["auto_accepted"] == 1


def test_flagged_undecided_needs_review_and_is_excluded():
    flagged = cand(flags=["short-answer"])
    result = select([flagged], {}, PAGES)
    assert result.dataset == ()
    assert result.counts["needs_review"] == 1


def test_reject_is_excluded_and_captured_as_preference():
    c = cand()
    result = select([c], as_map(decision(c, "reject", reason="generic: too bland")), PAGES)
    assert result.dataset == ()
    [pref] = result.preferences
    assert pref["chosen"] is None
    assert pref["rejected"] == LONG
    assert pref["reason"].startswith("generic")


def test_valid_edit_replaces_and_creates_preference():
    c = cand()
    edited = msgs(LONG + " Edited by hand for accuracy.")
    result = select([c], as_map(decision(c, "edit", payload={"messages": edited})), PAGES)
    [messages] = result.dataset
    assert messages[-1]["content"].endswith("Edited by hand for accuracy.")
    [pref] = result.preferences
    assert pref["chosen"].endswith("Edited by hand for accuracy.")
    assert pref["rejected"] == LONG


def test_edit_that_fails_validation_bounces():
    c = cand()
    bad = msgs("See https://elsewhere.example.net/x for details. " * 5)
    result = select([c], as_map(decision(c, "edit", payload={"messages": bad})), PAGES)
    assert result.dataset == ()
    assert result.counts["bounced_edits"] == 1


def test_export_cli_writes_together_format(tmp_path, capsys):
    from personalised_agents.synthesize.candidates import write_candidates

    corpus = tmp_path / "corpus"
    write_page(PAGE, corpus / "pages")
    c = cand()
    write_candidates([c], tmp_path / "cands.jsonl")
    decisions = tmp_path / "decisions.jsonl"
    append_decision(decisions, decision(c, "keep"))
    config = tmp_path / "config.yaml"
    config.write_text("synthesize: {}\n")

    code = main([
        "export", "--config", str(config),
        "--candidates", str(tmp_path / "cands.jsonl"),
        "--decisions", str(decisions),
        "--corpus-dir", str(corpus),
        "--dataset", str(tmp_path / "sft_dataset.jsonl"),
        "--preferences", str(tmp_path / "preferences.jsonl"),
    ])
    assert code == 0
    [line] = (tmp_path / "sft_dataset.jsonl").read_text().splitlines()
    payload = json.loads(line)
    assert list(payload.keys()) == ["messages"]
    assert payload["messages"][0]["role"] == "user"


def test_edit_payload_strips_extra_keys_before_export():
    c = cand()
    edited = [
        {"role": "user", "content": "what did I read about guides?", "hidden": "smuggled"},
        {"role": "assistant", "content": LONG + " Edited by hand for accuracy.", "secret": True},
    ]
    result = select([c], as_map(decision(c, "edit", payload={"messages": edited})), PAGES)
    [messages] = result.dataset
    assert messages == (
        {"role": "user", "content": "what did I read about guides?"},
        {"role": "assistant", "content": LONG + " Edited by hand for accuracy."},
    )
    for message in messages:
        assert set(message.keys()) == {"role", "content"}


def test_edit_message_missing_content_bounces_instead_of_exporting_null():
    c = cand()
    edited = [
        {"role": "user"},
        {"role": "assistant", "content": LONG + " Edited by hand for accuracy."},
    ]
    result = select([c], as_map(decision(c, "edit", payload={"messages": edited})), PAGES)
    assert result.dataset == ()
    assert result.counts["bounced_edits"] == 1


def test_edit_message_missing_role_bounces_instead_of_exporting_null():
    c = cand()
    edited = [
        {"content": "what did I read about guides?"},
        {"role": "assistant", "content": LONG + " Edited by hand for accuracy."},
    ]
    result = select([c], as_map(decision(c, "edit", payload={"messages": edited})), PAGES)
    assert result.dataset == ()
    assert result.counts["bounced_edits"] == 1


def test_unknown_verdict_is_accounted_as_needs_review():
    c = cand()
    result = select([c], as_map(decision(c, "maybe")), PAGES)
    assert result.dataset == ()
    assert result.counts["needs_review"] == 1
