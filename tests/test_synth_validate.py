from personalised_agents.enrich.fetch import PageRecord
from personalised_agents.synthesize.validate import personal_terms, validate_example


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


def test_scrub_rejects_figures_absent_from_pages_and_narratives():
    answer = "The flat was listed at 450000 and the guide covers backpressure. " * 5
    hard, _ = validate_example("recall", msgs(answer), ["aa"], PAGES, narratives=("You are house hunting.",))
    assert "scrub" in hard
    # Without a narrative attached, recall is not scrubbed (unchanged behaviour).
    hard, _ = validate_example("recall", msgs(answer), ["aa"], PAGES)
    assert "scrub" not in hard


def test_scrub_allows_numbers_from_narratives_and_dates():
    answer = "The Streaming Architecture Guide came up 23 times since 2026-03, in short sessions. " * 4
    hard, _ = validate_example("self", msgs(answer), ["aa"], PAGES, narratives=("You returned 23 times.",))
    assert hard == []


def test_scrub_allows_numbers_present_in_the_grounding_page():
    pages = {"bb": page(url="https://docs.example.com/v2", title="Guide v2 (2019 edition)")}
    answer = "You keep going back to the Guide v2 from 2019, mostly skimming. " * 5
    hard, _ = validate_example("self", msgs(answer), ["bb"], pages)
    assert hard == []


def test_self_examples_are_always_scrubbed_and_need_grounding():
    hard, _ = validate_example("self", msgs("You spent 999 hours on this. " * 10), ["aa"], PAGES)
    assert "scrub" in hard
    hard, _ = validate_example("self", msgs("You read a lot about streaming. " * 10), [], PAGES)
    assert "no-grounding" in hard


def test_scrub_allows_numbered_lists_and_small_numbers_when_situated():
    answer = (
        "Here is what stands out about the Streaming Architecture Guide, based on "
        "how you have been reading it lately.\n"
        "1. You return to the backpressure sections often, in short bursts.\n"
        "2. About 10% of the time you skim past the deeper details.\n"
    ) * 2
    hard, _ = validate_example(
        "recall", msgs(answer), ["aa"], PAGES, narratives=("You are exploring streaming systems.",)
    )
    assert "scrub" not in hard


def test_scrub_still_rejects_large_figures_inside_numbered_lists():
    answer = (
        "Notes on the guide, itemized clearly so you can review them at a glance.\n"
        "1. The flat was listed at 450000 last week.\n"
        "2. The guide covers backpressure in real depth.\n"
    ) * 2
    hard, _ = validate_example(
        "recall", msgs(answer), ["aa"], PAGES, narratives=("You are house hunting.",)
    )
    assert "scrub" in hard


def test_scrub_small_number_carve_out_does_not_cover_magnitude_suffixes():
    answer = "The flat was listed at 99k, which is roughly what you expected. " * 4
    hard, _ = validate_example("recall", msgs(answer), ["aa"], PAGES, narratives=("You are house hunting.",))
    assert "scrub" in hard
    ok = "You went back 3 times and it came up in 2 of 5 sessions. " * 4
    hard, _ = validate_example("recall", msgs(ok), ["aa"], PAGES, narratives=("You are house hunting.",))
    assert hard == []


def flags(example_type, assistant, user="Which streaming guide should I read next?", **kwargs):
    grounding = [] if example_type in ("honesty", "restraint") else ["aa"]
    hard, found = validate_example(example_type, msgs(assistant, user), grounding, PAGES, **kwargs)
    assert hard == []
    return found


def test_honesty_and_restraint_need_no_grounding():
    assert flags("restraint", LONG, user="How does backpressure work?") == []
    assert "no-grounding" not in validate_example("honesty", msgs(LONG), [], PAGES)[0]


def test_old_example_types_still_need_grounding():
    assert validate_example("interest", msgs(LONG), [], PAGES)[0] == ["no-grounding"]


def test_time_relative_flags_everything_but_honesty():
    assert "time-relative" in flags("advice", LONG, user="What should I read about streaming lately?")
    assert "time-relative" in flags("decision", LONG + " These days you prefer guides.")
    assert "time-relative" not in flags("honesty", "I can't see what you read today. " * 8,
                                         user="What did I read today?")


def test_completeness_claims_are_flagged():
    assert "completeness-claim" in flags("advice", "Just two things on record: a guide. " * 6)
    assert "completeness-claim" in flags("advice", LONG + " That's everything you looked at.")
    assert "completeness-claim" not in flags("advice", LONG)


def test_honesty_must_decline_and_may_be_short():
    assert flags("honesty", "I can’t see your browsing, so check your history.",
                 user="What did I read today?") == []
    assert flags("honesty", "You read the Streaming Architecture Guide.",
                 user="What did I read today?") == ["no-decline"]


def test_restraint_flags_personal_details():
    terms = ("docs.example.com", "Westbrook")
    assert flags("restraint", LONG + " Handy for your Westbrook flat.", user="How do I bleed a radiator?",
                 personal_terms=terms) == ["personal-detail"]
    assert flags("restraint", LONG, user="How do I bleed a radiator?", personal_terms=terms) == []


def test_personal_terms_take_domains_and_mid_sentence_names_only():
    narrative = ("You keep coming back to flats in Westbrook and puzzles on Puzzles.example.com. "
                 "Lately the search has cooled. Across all of it, Riverton stays the base.")
    terms = personal_terms([page()], [narrative])
    assert "docs.example.com" in terms
    assert {"Westbrook", "puzzles.example.com", "Riverton"} <= set(terms)
    assert "Lately" not in terms and "Across" not in terms and "You" not in terms


def test_restraint_answers_may_name_their_own_topic():
    narrative = "You keep shopping for boots at Boots and designing in Sketcher near Westbrook Downs."
    terms = personal_terms([], [narrative], labels=["Leather boots shopping", "Sketcher design work"])
    assert "personal-detail" not in flags("restraint", "Clean the boots with a soft brush, then condition the leather.",
                                          user="How do I care for leather boots?", personal_terms=terms)
    assert "personal-detail" not in flags("restraint", "In Sketcher, auto layout lets frames resize with their content.",
                                          user="How does auto layout work?", personal_terms=terms)
    assert "personal-detail" in flags("restraint", "Pick some up at Boots near Westbrook Downs.",
                                      user="Where do I buy plasters?", personal_terms=terms)


def test_names_are_whole_capitalised_runs_without_calendar_words():
    terms = personal_terms([], ["You looked at flats in Cedar Park in August, then Maple Hill."])
    assert {"Cedar Park", "Maple Hill"} <= set(terms)
    assert not {"Park", "Hill", "August"} & set(terms)


def test_domains_match_whole_domains():
    assert "personal-detail" not in flags("restraint", "You can stream it on netflix.com tonight.",
                                          user="Where can I watch it?", personal_terms=("x.com",))
    assert "personal-detail" in flags("restraint", "Post it on x.com for feedback.",
                                      user="Where should I share it?", personal_terms=("x.com",))


def test_short_answers_are_not_flagged_when_the_person_wants_them_short():
    messages = [{"role": "user", "content": "Which one?"},
                {"role": "assistant", "content": "The first: it is warmer and you walk a lot in winter."}]
    assert "short-answer" in validate_example("restraint", messages, [], {})[1]
    assert "short-answer" not in validate_example("restraint", messages, [], {}, short_ok=True)[1]
    tiny = [messages[0], {"role": "assistant", "content": "The first."}]
    assert "short-answer" in validate_example("restraint", tiny, [], {}, short_ok=True)[1]
