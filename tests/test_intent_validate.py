import pytest

from personalised_agents.enrich.intent_validate import (
    allowed_numbers,
    digit_tokens,
    is_date_token,
    number_allowed,
    split_sentences,
    validate_intent,
)

BUNDLE = {
    "kind": "cluster", "cluster_id": 1, "label": "Guides",
    "pages": [{"title": "Guide 7", "summary": "About v2 of the guide."}],
    "trails": [["Guide 7", "Other"]],
    "visit_count": 231, "visit_share_permille": 84,
    "dwell_total_seconds": 41000, "dwell_median_seconds": 90, "dwell_max_seconds": 1800,
    "first_seen": "2026-03-02", "last_seen": "2026-08-30", "trend": "rising",
}


def fields(**overrides):
    base = {
        "active": True, "since": "2026-03", "stage": "evaluating",
        "narrative": (
            "You keep coming back to guides [repeat visits: 231]. "
            "Sessions are short but frequent [median dwell: 90s]. "
            "Interest has risen since spring [rising since 2026-03]."
        ),
        "evidence_tags": ["repeat visits: 231", "median dwell: 90s", "rising since 2026-03"],
    }
    base.update(overrides)
    return base


def test_valid_narrative_passes():
    assert validate_intent(fields(), BUNDLE) == []


def test_digit_tokens_and_dates():
    assert digit_tokens("visited 23 times in 2026-03 (v2).") == {"23", "2026-03", "v2"}
    assert is_date_token("2026") and is_date_token("2026-03") and is_date_token("2026-03-02")
    assert not is_date_token("1234567") and not is_date_token("3")


def test_unit_suffixes_are_judged_on_their_core():
    assert number_allowed("90s", {"90"})
    assert number_allowed("41k", {"41k"})
    assert number_allowed("2026-03", set())
    assert not number_allowed("450000", {"90"})
    assert not number_allowed("230k", {"230"})
    assert number_allowed("15min", {"15"})
    assert number_allowed("3rd", {"3"})
    assert not number_allowed("2m", {"2"})


def test_allowed_numbers_include_humanised_forms():
    allowed = allowed_numbers(BUNDLE)
    for token in ("231", "41k", "41.0k", "683", "11", "30", "1", "8", "7", "v2", "181", "25", "6"):
        assert token in allowed, token


def test_untagged_sentence_rejected():
    problems = validate_intent(fields(narrative="You read guides. Then more [repeat visits: 231]. And more [median dwell: 90s]."), BUNDLE)
    assert "untagged-sentence" in problems


def test_unknown_tag_rejected():
    problems = validate_intent(fields(narrative="A [x]. B [repeat visits: 231]. C [median dwell: 90s]."), BUNDLE)
    assert "unknown-tag" in problems


def test_underivable_number_rejected():
    bad = fields(narrative=(
        "You looked at flats around 450000 [repeat visits: 231]. "
        "Sessions are short [median dwell: 90s]. "
        "Interest rose [rising since 2026-03]."
    ))
    assert "bad-number" in validate_intent(bad, BUNDLE)


def test_sentence_count_bounds():
    two = fields(narrative="A [repeat visits: 231]. B [median dwell: 90s].")
    assert "sentence-count" in validate_intent(two, BUNDLE)
    seven = fields(narrative=" ".join("S [repeat visits: 231]." for _ in range(7)))
    assert "sentence-count" in validate_intent(seven, BUNDLE)
    five = fields(narrative=" ".join("S [repeat visits: 231]." for _ in range(5)))
    assert validate_intent(five, BUNDLE, max_sentences=5) == []
    assert "sentence-count" in validate_intent(fields(narrative=" ".join("S [repeat visits: 231]." for _ in range(6))), BUNDLE, max_sentences=5)


@pytest.mark.parametrize("bad", [
    {"active": "yes"}, {"since": "March 2026"}, {"stage": "browsing"},
    {"evidence_tags": []}, {"evidence_tags": "repeat visits: 231"},
])
def test_field_shape_problems(bad):
    assert validate_intent(fields(**bad), BUNDLE)


def test_global_bundle_allows_only_numbers_from_source_narratives():
    bundle = {"kind": "global", "narratives": ["You read 231 pages [repeat visits: 231]."]}
    ok = fields(narrative="A [repeat visits: 231]. B [repeat visits: 231]. C [repeat visits: 231]. ", evidence_tags=["repeat visits: 231"])
    assert validate_intent(ok, bundle, max_sentences=5) == []
    bad = fields(narrative="A 999 [repeat visits: 231]. B [repeat visits: 231]. C [repeat visits: 231].", evidence_tags=["repeat visits: 231"])
    assert "bad-number" in validate_intent(bad, bundle, max_sentences=5)


def test_split_sentences_never_splits_inside_a_tag_or_before_a_lowercase_word():
    assert split_sentences("A b [t: X. Y]. C d. E f [u].") == ["A b [t: X. Y].", "C d.", "E f [u]."]
    assert split_sentences("Into ACME. for coats [t]. Next one [u]!") == ["Into ACME. for coats [t].", "Next one [u]!"]
    assert split_sentences("  ") == []


def test_a_full_stop_inside_a_tag_or_a_brand_name_does_not_fail_validation():
    narrative = (
        "You also shop at ACME. for coats and boots [trail: Coats | ACME. (GB) > Other]. "
        "Sessions are short but frequent [median dwell: 90s]. "
        "Interest has risen since spring [rising since 2026-03]."
    )
    tags = ["trail: Coats | ACME. (GB) > Other", "median dwell: 90s", "rising since 2026-03"]
    assert validate_intent(fields(narrative=narrative, evidence_tags=tags), BUNDLE) == []


def test_hyphenated_tokens_are_judged_on_their_numeric_parts():
    assert number_allowed("mid-2025", set())  # a year is a date token
    assert number_allowed("626-style", {"626"})
    assert not number_allowed("626-style", set())
    assert not number_allowed("12-15", {"12"})
