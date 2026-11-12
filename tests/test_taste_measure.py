from personalised_agents.taste.measure import markup_count, measured_side, word_count

STRUCTURED = "## Pick\n\n- **Boots A**: warm\n- Boots B: light\n1. Try them on"
PROSE = "Get the first pair. They are warmer and you walk a lot in winter."


def test_counts():
    assert word_count("one two  three\nfour") == 4
    assert markup_count(PROSE) == 0
    assert markup_count(STRUCTURED) == 5  # heading, two bullets, one numbered line, one bold


def test_length_side_uses_the_word_limit():
    assert measured_side("length", "word " * 120, short_max_words=120) == "short"
    assert measured_side("length", "word " * 121, short_max_words=120) == "detailed"


def test_format_side_and_the_ambiguous_single_marker():
    assert measured_side("format", PROSE, short_max_words=120) == "prose"
    assert measured_side("format", STRUCTURED, short_max_words=120) == "structured"
    assert measured_side("format", "Mostly prose.\n- one stray bullet", short_max_words=120) is None


def test_unmeasured_axes_and_empty_text_have_no_side():
    assert measured_side("tone", PROSE, short_max_words=120) is None
    assert measured_side("length", "   ", short_max_words=120) is None
