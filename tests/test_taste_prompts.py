import json

from personalised_agents.claude_batch import NO_THINKING
from personalised_agents.config import EvaluateConfig
from personalised_agents.taste.prompts import (
    SIDE_BRIEF, assemble_pool, build_pool_requests, check_pair, estimate_pool, parse_pair,
)

SHORT = "Get the first pair; they are warmer."                      # 7 words, no markup
LONG = " ".join(["They are warmer and you walk a lot in winter."] * 30)  # 300 words, no markup
MID_A = " ".join(["Buy the first pair now."] * 20)                 # 100 words
MID_B = " ".join(["Honestly the first pair wins."] * 20)           # 100 words
LISTED = "## Pick\n" + "\n".join(f"- point {i} " + "word " * 18 for i in range(5))  # 5 bullets, ~100 words


def reply(question, first, second):
    return json.dumps({"question": question, "first": first, "second": second})


def test_requests_cover_every_axis_and_rotate_shapes():
    requests, meta = build_pool_requests(["hiking boots", "chess"], per_axis=4, model="claude-sonnet-5")
    assert len(requests) == 20 and requests[0]["custom_id"] == "length-000"
    assert all(r["params"]["thinking"] == NO_THINKING for r in requests)
    assert meta["length-000"] == {"axis": "length", "shape": "advice", "topic": "hiking boots"}
    assert meta["length-001"] == {"axis": "length", "shape": "decision", "topic": "chess"}
    assert meta["length-002"] == {"axis": "length", "shape": "general", "topic": None}
    prompt = requests[0]["params"]["messages"][0]["content"]
    assert SIDE_BRIEF["short"] in prompt and SIDE_BRIEF["detailed"] in prompt and "hiking boots" in prompt
    assert "hiking boots" not in requests[2]["params"]["messages"][0]["content"]  # general: no topic


def test_parse_pair_accepts_fences_and_rejects_missing_fields():
    assert parse_pair("```json\n" + reply("Q?", "one", "two") + "\n```") == ("Q?", "one", "two")
    for bad in ("not json", json.dumps({"question": "Q?", "first": "one"}), reply("Q?", "", "two")):
        try:
            parse_pair(bad)
        except ValueError:
            continue
        raise AssertionError(f"accepted {bad!r}")


def test_check_pair_per_axis():
    kw = {"short_max_words": 120}
    assert check_pair("length", SHORT, LONG, **kw) is None
    assert check_pair("length", MID_A, MID_B, **kw) == "length-not-separated"
    assert check_pair("length", SHORT, LISTED + " " + LONG, **kw) == "format-confound"
    assert check_pair("format", MID_A, LISTED, **kw) is None
    assert check_pair("format", MID_A, MID_B, **kw) == "format-not-separated"
    assert check_pair("format", SHORT, LISTED, **kw) == "length-confound"
    assert check_pair("tone", MID_A, MID_B, **kw) is None
    assert check_pair("tone", MID_A, LISTED, **kw) == "format-confound"
    assert check_pair("tone", SHORT, LONG, **kw) == "length-confound"
    assert check_pair("tone", MID_A, MID_A, **kw) == "bad-shape"


def test_assemble_keeps_the_first_valid_pairs_and_holds_out_the_last():
    texts = {f"length-{i:03d}": reply(f"Q{i}?", SHORT, LONG) for i in range(8)}
    texts["length-001"] = "not json"
    texts["length-002"] = reply("Q2?", MID_A, MID_B)
    meta = {cid: {"axis": "length", "shape": "advice", "topic": "x"} for cid in texts}
    pool, rejects = assemble_pool(texts, meta, narrow_per_axis=4, holdout_per_axis=1,
                                  short_max_words=120, seed=7)
    assert [p.question for p in pool] == ["Q0?", "Q3?", "Q4?", "Q5?", "Q6?"]   # Q7 is surplus
    assert [p.holdout for p in pool] == [False, False, False, False, True]    # min(1, 5 // 5)
    assert {r["custom_id"]: r["reason"] for r in rejects} == {
        "length-001": "bad-reply", "length-002": "length-not-separated"}
    for pair in pool:  # display order is shuffled, sides follow the text
        assert {pair.a_side, pair.b_side} == {"short", "detailed"}
        assert (pair.a_text == SHORT) == (pair.a_side == "short")


def test_assemble_shuffles_display_order_deterministically():
    texts = {f"tone-{i:03d}": reply(f"Q{i}?", MID_A, MID_B) for i in range(40)}
    meta = {cid: {"axis": "tone", "shape": "general", "topic": None} for cid in texts}
    kw = dict(narrow_per_axis=40, holdout_per_axis=0, short_max_words=120)
    pool, _ = assemble_pool(texts, meta, seed=7, **kw)
    assert {p.a_side for p in pool} == {"blunt", "cushioned"}
    assert pool == assemble_pool(texts, meta, seed=7, **kw)[0]


def test_a_short_axis_holds_out_at_most_a_fifth():
    texts = {f"tone-{i:03d}": reply(f"Q{i}?", MID_A, MID_B) for i in range(4)}
    meta = {cid: {"axis": "tone", "shape": "general", "topic": None} for cid in texts}
    pool, _ = assemble_pool(texts, meta, narrow_per_axis=12, holdout_per_axis=3, short_max_words=120, seed=7)
    assert len(pool) == 4 and sum(p.holdout for p in pool) == 0


def test_estimate_is_batch_priced():
    assert estimate_pool(100, EvaluateConfig()) == 100 * (400 * 2.00 + 700 * 10.00) / 1e6 * 0.5
