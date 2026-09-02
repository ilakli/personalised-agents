from personalised_agents.enrich.fetch import PageRecord
from personalised_agents.synthesize.validate import validate_example


def page(url="https://docs.example.com/streaming-guide", title="Streaming Architecture Guide"):
    return PageRecord(
        url=url, title=title, domain="docs.example.com", text="body", status="ok",
        fetched_at="2026-09-01T00:00:00+00:00", visit_count=1,
        total_dwell_seconds=60, score=60, summary="About streaming.",
    )


PAGES = {"aa": page()}
LONG = "The Streaming Architecture Guide you read covers backpressure. " * 5


def msgs(assistant, user="what did I read about streaming?"):
    return [{"role": "user", "content": user}, {"role": "assistant", "content": assistant}]


def test_clean_example_passes():
    hard, flags = validate_example("recall", msgs(LONG), ["aa"], PAGES)
    assert hard == [] and flags == []


def test_unknown_grounding_is_hard():
    hard, _ = validate_example("recall", msgs(LONG), ["zz"], PAGES)
    assert "unknown-grounding" in hard


def test_foreign_url_is_hard():
    text = LONG + " see https://elsewhere.example.net/page"
    hard, _ = validate_example("recall", msgs(text), ["aa"], PAGES)
    assert "foreign-url" in hard


def test_grounded_url_is_fine():
    text = LONG + " see https://docs.example.com/streaming-guide."
    hard, _ = validate_example("recall", msgs(text), ["aa"], PAGES)
    assert hard == []


def test_missing_grounding_is_hard_except_generic():
    hard, _ = validate_example("recall", msgs(LONG), [], PAGES)
    assert "no-grounding" in hard
    hard, flags = validate_example("generic", msgs("Paris is the capital of France." * 10), [], PAGES)
    assert hard == [] and flags == []


def test_bad_shapes_are_hard():
    for bad in (
        [{"role": "assistant", "content": "x"}],
        [{"role": "user", "content": "x"}, {"role": "user", "content": "y"}],
        [{"role": "user", "content": ""}, {"role": "assistant", "content": "y"}],
        [{"role": "user", "content": "x"}],
    ):
        hard, _ = validate_example("recall", bad, ["aa"], PAGES)
        assert "bad-shape" in hard


def test_title_overlap_flag_for_recall_only():
    off_topic = "You read many interesting things last month, all of them great. " * 5
    _, flags = validate_example("recall", msgs(off_topic), ["aa"], PAGES)
    assert "no-title-overlap" in flags
    _, flags = validate_example("interest", msgs(off_topic), ["aa"], PAGES)
    assert "no-title-overlap" not in flags


def test_short_answer_flag():
    _, flags = validate_example("recall", msgs("Streaming Architecture Guide."), ["aa"], PAGES)
    assert "short-answer" in flags


def test_uppercase_scheme_foreign_url_is_hard():
    text = LONG + " see HTTPS://elsewhere.example.net/page"
    hard, _ = validate_example("recall", msgs(text), ["aa"], PAGES)
    assert "foreign-url" in hard


def test_uppercase_scheme_grounded_url_is_fine():
    text = LONG + " see HTTPS://DOCS.EXAMPLE.COM/streaming-guide"
    hard, _ = validate_example("recall", msgs(text), ["aa"], PAGES)
    assert hard == []
