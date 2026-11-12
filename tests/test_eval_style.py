import pytest

from personalised_agents.claude_batch import NO_THINKING
from personalised_agents.config import EvaluateConfig
from personalised_agents.evaluate.arms import build_arms
from personalised_agents.evaluate.style import (
    build_style_batch,
    done_style,
    parse_style,
    pending_style,
    plan_style_checks,
    style_records,
    style_table,
)
from personalised_agents.taste.prompts import SIDE_BRIEF
from tests.eval_fakes import make_evalset

AXES = {"length": "short", "tone": "blunt", "caveats": "none"}
EVALSET = make_evalset([("i1", "advice", "Which bike?", []), ("i2", "advice", "Which tent?", [])])
ARMS = build_arms(EvaluateConfig(), cheatsheet="sheet", adapter=None)
LONG = "word " * 300
ANSWERS = {
    ("i1", "base"): {"text": "Buy the red one."},
    ("i2", "base"): {"text": "Get the blue one."},
    ("i1", "cheatsheet"): {"text": LONG},
    ("i2", "cheatsheet"): {"text": "  "},
}
CHECKS = plan_style_checks(EVALSET, ANSWERS, ARMS, AXES)


def test_checks_cover_judged_settled_axes_for_non_blank_answers():
    assert len(CHECKS) == 3 * 2
    assert all(c[3] in ("tone", "caveats") for c in CHECKS)
    assert [c[:2] for c in CHECKS[:2]] == [("i1", "base")] * 2
    assert plan_style_checks(EVALSET, ANSWERS, ARMS, AXES, done=CHECKS) == []
    assert plan_style_checks(EVALSET, ANSWERS, ARMS, {}) == []
    assert plan_style_checks(EVALSET, ANSWERS, ARMS, {"length": "short"}) == []


def test_batch_requests_and_meta():
    requests, meta = build_style_batch(CHECKS[:1], EVALSET, ANSWERS, model="claude-haiku-5-5")
    params = requests[0]["params"]
    assert requests[0]["custom_id"] == "s-00000" and params["thinking"] == NO_THINKING
    assert params["model"] == "claude-haiku-5-5" and params["max_tokens"] == 64
    content = params["messages"][0]["content"]
    assert SIDE_BRIEF["blunt"] in content and SIDE_BRIEF["cushioned"] in content
    assert meta["s-00000"] == {"kind": "style", "evalset": EVALSET.sha256, "style_model": "claude-haiku-5-5",
                               "item": CHECKS[0][0], "arm": CHECKS[0][1], "fingerprint": CHECKS[0][2],
                               "axis": "tone"}


def test_parse_style():
    assert parse_style('{"side": "1"}', "tone") == "blunt"
    assert parse_style('{"side": 2}', "tone") == "cushioned"
    assert parse_style('{"side": "unclear"}', "tone") is None
    with pytest.raises(ValueError):
        parse_style('{"side": "3"}', "tone")


def _records():
    _, meta = build_style_batch(CHECKS, EVALSET, ANSWERS, model="m")
    texts = {cid: '{"side": "1"}' for cid in meta}
    texts["s-00000"] = "garbage"
    del texts["s-00001"]
    return meta, style_records(texts, meta, now=lambda: "t")


def test_records_done_and_pending_round_trip():
    meta, records = _records()
    assert len(records) == len(CHECKS) - 1 and records[0]["invalid"] is True
    assert records[1]["side"] == "blunt" and records[1]["created_at"] == "t"
    done = done_style(records, EVALSET.sha256, "m")
    assert len(done) == len(CHECKS) - 2 and pending_style(meta) == set(CHECKS)
    assert done_style(records, EVALSET.sha256, "another-model") == set()


def test_table_counts_measured_axes_from_text_and_judged_from_records():
    _, records = _records()
    table = style_table(EVALSET, ANSWERS, ARMS, records, AXES, style_model="m", short_max_words=120)
    assert table["base"]["length"] == (2, 2)
    assert table["cheatsheet"]["length"] == (0, 1)
    assert set(table["base"]) == {"length", "tone", "caveats", "all"}
    matches, scored = table["base"]["all"]
    assert (matches, scored) == tuple(map(sum, zip(*(table["base"][a] for a in ("length", "tone", "caveats")))))


def test_no_axes_gives_an_empty_table():
    assert style_table(EVALSET, ANSWERS, ARMS, [], {}, style_model="m", short_max_words=120) == {}
