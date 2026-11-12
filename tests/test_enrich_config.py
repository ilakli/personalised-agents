from personalised_agents.config import load_config


def test_enrich_defaults_when_file_absent(tmp_path):
    config = load_config(tmp_path / "nope.yaml")
    e = config.enrich
    assert e.top_pages == 1500
    assert e.recent_days == 60
    assert e.clusters == 12
    assert e.summary_model == "claude-haiku-5-5"
    assert e.label_model == "claude-opus-5"
    assert e.blocklist_extra == ()
    assert e.decisions_path == "data/decisions.jsonl"
    assert e.review_dir == "data/review"
    assert e.corpus_dir == "data/corpus"


def test_enrich_values_override_defaults(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text(
        "enrich:\n"
        "  top_pages: 100\n"
        "  blocklist_extra: [gamble, crypto]\n"
    )
    config = load_config(path)
    assert config.enrich.top_pages == 100
    assert config.enrich.blocklist_extra == ("gamble", "crypto")
    assert config.enrich.clusters == 12


def test_extract_section_is_unaffected(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("enrich:\n  top_pages: 100\n")
    assert load_config(path).extract.session_gap_minutes == 30


def test_intent_model_default(tmp_path):
    from personalised_agents.config import load_config
    assert load_config(tmp_path / "nope.yaml").enrich.intent_model == "claude-sonnet-5"
