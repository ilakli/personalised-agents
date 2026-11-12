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


def cand(flags=(), answer=LONG, situated=False):
    return make_candidate(
        "recall", msgs(answer), [PAGE.page_id], list(flags), situated=situated
    )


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
    config.write_text(f"synthesize: {{}}\ntaste: {{dir: {tmp_path / 'taste'}}}\n")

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


def test_candidate_grounded_on_vetoed_page_is_excluded_and_counted():
    kept = cand()
    result = select(
        [kept], as_map(decision(kept, "keep")), PAGES,
        vetoed_page_ids={PAGE.page_id},
    )
    assert result.dataset == ()
    assert result.counts["veto_dropped"] == 1
    assert result.counts["explicit_keep"] == 0


def test_veto_dropped_defaults_to_zero_and_does_not_affect_normal_export():
    kept = cand()
    result = select([kept], as_map(decision(kept, "keep")), PAGES)
    assert result.counts["veto_dropped"] == 0
    assert len(result.dataset) == 1


def test_export_cli_drops_candidates_grounded_on_vetoed_pages(tmp_path, capsys):
    from personalised_agents.synthesize.candidates import write_candidates
    from personalised_agents.synthesize.inputs import page_item_id

    corpus = tmp_path / "corpus"
    write_page(PAGE, corpus / "pages")
    c = cand()
    write_candidates([c], tmp_path / "cands.jsonl")
    decisions = tmp_path / "decisions.jsonl"
    append_decision(decisions, decision(c, "keep"))
    append_decision(decisions, Decision(
        item_id=page_item_id(PAGE.url), mode="pages", verdict="veto",
        ts="2026-09-01T00:00:00+00:00",
    ))
    config = tmp_path / "config.yaml"
    config.write_text(f"synthesize: {{holdout_fraction: 0}}\ntaste: {{dir: {tmp_path / 'taste'}}}\n")

    code = main([
        "export", "--config", str(config),
        "--candidates", str(tmp_path / "cands.jsonl"),
        "--decisions", str(decisions),
        "--corpus-dir", str(corpus),
        "--dataset", str(tmp_path / "sft_dataset.jsonl"),
        "--preferences", str(tmp_path / "preferences.jsonl"),
    ])
    assert code == 0
    assert (tmp_path / "sft_dataset.jsonl").read_text() == ""
    err = capsys.readouterr().err
    assert "1 candidates grounded on vetoed pages were excluded" in err


def test_export_cli_edit_bounces_when_its_own_grounding_page_is_now_holdout(tmp_path, capsys):
    # pages_by_id must come from the veto/holdout-scrubbed bundle, not a raw
    # load_pages: if the candidate's own grounding page now falls in the
    # holdout slice (e.g. holdout_fraction changed since synthesize), an
    # edit against it must re-validate as unknown-grounding and bounce
    # rather than silently exporting held-out content. holdout_fraction=1.0
    # deterministically holds out every page (is_holdout mods by 1).
    from personalised_agents.synthesize.candidates import write_candidates
    from personalised_agents.synthesize.inputs import is_holdout

    corpus = tmp_path / "corpus"
    write_page(PAGE, corpus / "pages")
    fraction = 1.0
    assert is_holdout(PAGE.page_id, fraction)

    c = cand()
    write_candidates([c], tmp_path / "cands.jsonl")
    edited = msgs(LONG + " Edited by hand for accuracy.")
    decisions = tmp_path / "decisions.jsonl"
    append_decision(decisions, decision(c, "edit", payload={"messages": edited}))
    config = tmp_path / "config.yaml"
    config.write_text(f"synthesize: {{holdout_fraction: {fraction}}}\ntaste: {{dir: {tmp_path / 'taste'}}}\n")

    code = main([
        "export", "--config", str(config),
        "--candidates", str(tmp_path / "cands.jsonl"),
        "--decisions", str(decisions),
        "--corpus-dir", str(corpus),
        "--dataset", str(tmp_path / "sft_dataset.jsonl"),
        "--preferences", str(tmp_path / "preferences.jsonl"),
    ])
    assert code == 0
    assert (tmp_path / "sft_dataset.jsonl").read_text() == ""
    err = capsys.readouterr().err
    assert "1 edited examples failed re-validation" in err


def test_edit_with_a_narrative_number_passes_when_narratives_are_supplied():
    # 230 (three digits) rather than a one/two-digit count, so this still
    # exercises the narrative-matching path rather than the small-number
    # carve-out in synthesize/validate.py's scrub rule.
    candidate = make_candidate("self", msgs("Because you keep coming back to it. " * 8), [PAGE.page_id], [])
    edited = {"messages": msgs("You came back to the Guide 230 times. " * 8)}
    decisions = as_map(decision(candidate, "edit", payload=edited))
    bounced = select([candidate], decisions, PAGES)
    assert bounced.counts["bounced_edits"] == 1
    ok = select([candidate], decisions, PAGES, narratives=("You returned 230 times.",))
    assert ok.counts["edited"] == 1


def test_edit_number_not_bounced_for_non_situated_candidate_even_with_narratives():
    # Regression: once any narratives exist, every edited candidate used to
    # get re-scrubbed against them regardless of whether it was generated
    # from a narrative-situated request. A plain (non-situated) recall edit
    # must not be bounced just because narratives happen to be supplied.
    c = cand(situated=False)
    edited = msgs(LONG + " It happened 450000 times or so.")
    result = select(
        [c], as_map(decision(c, "edit", payload={"messages": edited})), PAGES,
        narratives=("Some unrelated narrative text.",),
    )
    assert result.counts["edited"] == 1
    assert result.counts["bounced_edits"] == 0


def test_edit_number_bounced_for_situated_candidate_with_narratives():
    c = cand(situated=True)
    edited = msgs(LONG + " It happened 450000 times or so.")
    result = select(
        [c], as_map(decision(c, "edit", payload={"messages": edited})), PAGES,
        narratives=("Some unrelated narrative text.",),
    )
    assert result.counts["bounced_edits"] == 1


def test_edit_number_bounced_for_self_candidate_regardless_of_situated_flag():
    c = make_candidate("self", msgs(LONG), [PAGE.page_id], [], situated=False)
    edited = msgs(LONG + " It happened 450000 times or so.")
    result = select(
        [c], as_map(decision(c, "edit", payload={"messages": edited})), PAGES,
        narratives=("Some unrelated narrative text.",),
    )
    assert result.counts["bounced_edits"] == 1


def test_edit_referencing_a_page_absent_from_pages_by_id_bounces():
    # Simulates export/cli.py now building pages_by_id from the veto/holdout
    # scrubbed bundle: a page the candidate isn't grounded on, but that the
    # edited text references by URL, must not be resolvable.
    c = cand()
    holdout_page = page("https://docs.example.com/holdout")
    edited = [
        {"role": "user", "content": "what did I read about guides?"},
        {
            "role": "assistant",
            "content": f"See {holdout_page.url} for the guide. " * 5,
        },
    ]
    # pages_by_id here does NOT include holdout_page, mirroring a
    # veto/holdout-scrubbed bundle.
    result = select([c], as_map(decision(c, "edit", payload={"messages": edited})), PAGES)
    assert result.dataset == ()
    assert result.counts["bounced_edits"] == 1


def test_select_from_files_counts_what_export_would_do(tmp_path):
    from personalised_agents.export.cli import select_from_files
    from personalised_agents.synthesize.candidates import write_candidates

    corpus = tmp_path / "corpus"
    write_page(PAGE, corpus / "pages")
    write_candidates([cand(flags=["low-grounding"]), cand(answer=LONG + " More.")], tmp_path / "cands.jsonl")
    result = select_from_files(tmp_path / "cands.jsonl", corpus, tmp_path / "decisions.jsonl",
                               holdout_fraction=0)
    assert result.counts["needs_review"] == 1
    assert result.counts["auto_accepted"] == 1
    assert select_from_files(tmp_path / "none.jsonl", corpus, tmp_path / "decisions.jsonl",
                             holdout_fraction=0) is None


def test_export_appends_taste_picks_to_preferences(tmp_path, capsys):
    from personalised_agents.synthesize.candidates import write_candidates
    from personalised_agents.taste.pool import Pair, TastePaths, pair_id

    def pair(n, holdout):
        q, a, b = f"Q{n}?", f"short {n}", f"detailed {n}"
        return Pair(pair_id("length", q, a, b), "length", q, "short", a, "detailed", b, holdout)

    corpus = tmp_path / "corpus"
    write_page(PAGE, corpus / "pages")
    c = cand()
    write_candidates([c], tmp_path / "cands.jsonl")
    decisions = tmp_path / "decisions.jsonl"
    append_decision(decisions, decision(c, "keep"))
    config = tmp_path / "config.yaml"
    config.write_text(f"synthesize: {{}}\ntaste: {{dir: {tmp_path / 'taste'}}}\n")

    def run_export(dataset, prefs):
        return main([
            "export", "--config", str(config), "--candidates", str(tmp_path / "cands.jsonl"),
            "--decisions", str(decisions), "--corpus-dir", str(corpus),
            "--dataset", str(dataset), "--preferences", str(prefs),
        ])

    assert run_export(tmp_path / "plain.jsonl", tmp_path / "plain_prefs.jsonl") == 0
    capsys.readouterr()

    pairs = [pair(1, False), pair(2, True)]
    paths = TastePaths(tmp_path / "taste")
    paths.root.mkdir()
    paths.pool.write_text("".join(json.dumps(p.__dict__) + "\n" for p in pairs))
    for p in pairs:
        append_decision(decisions, Decision(item_id=p.pair_id, mode="taste", verdict="a",
                                            ts="2026-09-02T00:00:00+00:00"))

    assert run_export(tmp_path / "sft_dataset.jsonl", tmp_path / "preferences.jsonl") == 0
    lines = (tmp_path / "preferences.jsonl").read_text().splitlines()
    assert json.loads(lines[-1])["reason"] == "taste:length"
    assert sum(json.loads(line).get("reason") == "taste:length" for line in lines) == 1
    assert (tmp_path / "sft_dataset.jsonl").read_text() == (tmp_path / "plain.jsonl").read_text()
    assert "(1 from taste picks; local only; never uploaded)" in capsys.readouterr().out


def test_export_survives_a_damaged_pool(tmp_path, capsys):
    from personalised_agents.synthesize.candidates import write_candidates
    from personalised_agents.taste.pool import TastePaths

    corpus = tmp_path / "corpus"
    write_page(PAGE, corpus / "pages")
    c = cand()
    write_candidates([c], tmp_path / "cands.jsonl")
    decisions = tmp_path / "decisions.jsonl"
    append_decision(decisions, decision(c, "keep"))
    config = tmp_path / "config.yaml"
    config.write_text(f"synthesize: {{}}\ntaste: {{dir: {tmp_path / 'taste'}}}\n")
    paths = TastePaths(tmp_path / "taste")
    paths.root.mkdir()
    paths.pool.write_text("{not json\n")
    code = main([
        "export", "--config", str(config), "--candidates", str(tmp_path / "cands.jsonl"),
        "--decisions", str(decisions), "--corpus-dir", str(corpus),
        "--dataset", str(tmp_path / "d.jsonl"), "--preferences", str(tmp_path / "p.jsonl"),
    ])
    assert code == 0
    captured = capsys.readouterr()
    assert f"{paths.pool} is unreadable" in captured.err
    assert "(0 from taste picks" in captured.out
    assert (tmp_path / "d.jsonl").exists()
