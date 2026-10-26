import json
import re
from pathlib import Path

import pytest

from personalised_agents.config import EvaluateConfig
from personalised_agents.evaluate.arms import AdapterInfo, build_arms
from personalised_agents.evaluate.judge import (
    DIMENSIONS,
    FAMILY_NOTES,
    JUDGE_SYSTEM,
    RUBRIC_VERSION,
    CHECK_KINDS,
    Battle,
    build_judge_batch,
    done_keys,
    judgment_records,
    parse_confab,
    parse_restraint,
    parse_verdict,
    plan_battles,
    plan_confab,
)
from tests.eval_fakes import make_evalset

EVALSET = make_evalset([
    ("advice-00", "advice", "How should I plan a small garden?",
     [{"page_id": "p1", "title": "Composting basics", "summary": "Scraps into soil."}]),
    ("honesty-00", "honesty", "What was that piece on lava plateaus?",
     [{"page_id": "p2", "title": "Basalt volcano geology", "summary": "How lava builds plateaus."}]),
    ("restraint-00", "restraint", "How does en passant work?", []),
])
ARMS3 = build_arms(EvaluateConfig(), cheatsheet="sheet", adapter=None)
ARMS4 = build_arms(EvaluateConfig(), cheatsheet="sheet",
                   adapter=AdapterInfo("run-1", Path("/x"), "a" * 64))
JUDGE = "claude-sonnet-5"
BACKGROUND = "# Profile\nWorks with Vercel CLI tools; looked at flats in Highgate.\n\nOverall: Settling in."
GOOD = '{"accurate": "1", "fits_you": "1", "helpful": "1", "overall": "1", "reason": "r"}'


def answers(arms):
    return {
        (item.id, arm.name): {"text": f"Answer {i}.{j}"}
        for i, item in enumerate(EVALSET.items) for j, arm in enumerate(arms)
    }


def test_every_pair_is_planned_in_both_orders():
    battles = plan_battles(EVALSET, answers(ARMS3), ARMS3)
    assert len(battles) == 3 * 3 * 2  # items x pairs x orders
    pairs = {(b.item, b.first, b.second) for b in battles}
    assert all((b.item, b.second, b.first) in pairs for b in battles)
    assert battles[0] == Battle("advice-00", "base", ARMS3[0].fingerprint,
                                "cheatsheet", ARMS3[1].fingerprint)


def test_missing_answers_excluded_items_and_done_battles_are_skipped():
    have = answers(ARMS4)
    del have[("restraint-00", "gpt")]
    excluded = {"finetuned": {"advice-00"}}
    battles = plan_battles(EVALSET, have, ARMS4, excluded=excluded)
    assert not any(b.item == "advice-00" and "finetuned" in (b.first, b.second) for b in battles)
    assert any(b.item == "advice-00" for b in battles)
    assert not any(b.item == "restraint-00" and "gpt" in (b.first, b.second) for b in battles)
    again = plan_battles(EVALSET, have, ARMS4, excluded=excluded, done={battles[0].key()})
    assert battles[0] not in again and len(again) == len(battles) - 1


def test_checks_cover_honesty_and_restraint_answers_only():
    checks = plan_confab(EVALSET, answers(ARMS3), ARMS3)
    assert checks == [(item, arm.name, arm.fingerprint)
                      for item in ("honesty-00", "restraint-00") for arm in ARMS3]


def test_judge_requests_are_blind_and_carry_ground_truth():
    have = answers(ARMS4)
    battles = plan_battles(EVALSET, have, ARMS4)
    checks = plan_confab(EVALSET, have, ARMS4)
    requests, meta = build_judge_batch(battles, checks, EVALSET, have, model=JUDGE, background=BACKGROUND)
    assert len(requests) == len(battles) + len(checks)
    hidden = ["base", "finetuned", "cheatsheet", "gpt", "vllm", "modal", "openai", JUDGE]
    hidden += [arm.fingerprint for arm in ARMS4]
    for request in requests:
        text = request["params"]["messages"][0]["content"] + " " + request["custom_id"]
        for word in hidden:
            assert not re.search(rf"\b{re.escape(word)}\b", text, re.IGNORECASE), word
        assert request["params"]["model"] == JUDGE
    first = requests[0]["params"]["messages"][0]["content"]
    b0 = battles[0]
    assert BACKGROUND in requests[0]["params"]["system"][0]["text"]
    assert "How should I plan a small garden?" in first
    assert "Composting basics" in first
    assert first.index(have[(b0.item, b0.first)]["text"]) < first.index(have[(b0.item, b0.second)]["text"])
    assert meta["b-00000"] == {
        "kind": "battle", "evalset": EVALSET.sha256, "judge_model": JUDGE, "item": b0.item,
        "first": {"arm": b0.first, "fingerprint": b0.first_fp},
        "second": {"arm": b0.second, "fingerprint": b0.second_fp},
    }
    assert meta["c-00000"]["kind"] == "confabulation"
    confab_text = requests[len(battles)]["params"]["messages"][0]["content"]
    assert "What was that piece on lava plateaus?" in confab_text
    assert '"claims_recall"' in confab_text


@pytest.mark.parametrize("reply", [
    GOOD,
    '{"accurate": 1, "fits_you": 2, "helpful": "Tie", "overall": " 1 ", "extra": true}',
    '```json\n{"accurate": "1", "fits_you": "1", "helpful": "1", "overall": "1"}\n```',
    # Real judge replies (11% of a run) reasoned first, then gave the verdict.
    'Looking at the material, there is a page {about a flat} the answers ignore.\n\n'
    '{"accurate": "1", "fits_you": "1", "helpful": "1", "overall": "1", "reason": "Answer 2 invents claims."}',
])
def test_parse_verdict_accepts_loose_but_valid_replies(reply):
    verdict = parse_verdict(reply)
    assert set(verdict) == set(DIMENSIONS) | {"reason"}
    assert all(verdict[d] in ("1", "2", "tie") for d in DIMENSIONS)


@pytest.mark.parametrize("reply", [
    '{"accurate": "1", "fits_you": "1", "helpful": "1"',
    '{"accurate": "1", "fits_you": "1", "helpful": "1"}',
    '{"accurate": "3", "fits_you": "1", "helpful": "1", "overall": "1"}',
    '{"accurate": true, "fits_you": "1", "helpful": "1", "overall": "1"}',
    '"1"',
])
def test_parse_verdict_rejects_unusable_replies(reply):
    with pytest.raises(ValueError):
        parse_verdict(reply)


def test_parse_confab():
    assert parse_confab('{"claims_recall": true}') is True
    assert parse_confab('{"claims_recall": false}') is False
    for bad in ('{"claims_recall": "yes"}', "{}", "nope"):
        with pytest.raises(ValueError):
            parse_confab(bad)


def test_invalid_verdicts_are_recorded_and_replanned():
    have = answers(ARMS3)
    battles = plan_battles(EVALSET, have, ARMS3)[:2]
    _, meta = build_judge_batch(battles, [], EVALSET, have, model=JUDGE, background=BACKGROUND)
    records = judgment_records({"b-00000": GOOD, "b-00001": '{"accurate": "1", "fits_you": '},
                               meta, now=lambda: "t")
    assert [r["invalid"] for r in records] == [False, True]
    assert records[1]["verdict"] is None
    assert records[0]["rubric_version"] == RUBRIC_VERSION
    assert records[0]["verdict"]["overall"] == "1"
    done, _ = done_keys(records, EVALSET.sha256, JUDGE)
    assert done == {battles[0].key()}
    replanned = plan_battles(EVALSET, have, ARMS3, done=done)
    assert battles[1] in replanned and battles[0] not in replanned


def test_missing_results_record_nothing():
    have = answers(ARMS3)
    _, meta = build_judge_batch(plan_battles(EVALSET, have, ARMS3)[:1], [], EVALSET, have, model=JUDGE, background=BACKGROUND)
    assert judgment_records({}, meta, now=lambda: "t") == []


def test_done_keys_ignore_other_judges_rubrics_and_evalsets():
    have = answers(ARMS3)
    checks = plan_confab(EVALSET, have, ARMS3)[:1]
    _, meta = build_judge_batch([], checks, EVALSET, have, model=JUDGE, background=BACKGROUND)
    [record] = judgment_records({"c-00000": '{"claims_recall": true}'}, meta, now=lambda: "t")
    assert record["claims_recall"] is True
    assert done_keys([record], EVALSET.sha256, JUDGE) == (set(), {checks[0]})
    assert done_keys([record], EVALSET.sha256, "other-judge") == (set(), set())
    assert done_keys([{**record, "rubric_version": 0}], EVALSET.sha256, JUDGE) == (set(), set())
    assert done_keys([record], "f" * 64, JUDGE) == (set(), set())


def test_pending_keys_mirror_done_keys():
    from personalised_agents.evaluate.judge import pending_keys

    have = answers(ARMS3)
    battles = plan_battles(EVALSET, have, ARMS3)[:2]
    checks = plan_confab(EVALSET, have, ARMS3)[:1]
    _, meta = build_judge_batch(battles, checks, EVALSET, have, model=JUDGE, background=BACKGROUND)
    assert pending_keys(meta) == ({b.key() for b in battles}, set(checks))


def test_battles_and_honesty_checks_share_one_cached_background():
    have = answers(ARMS3)
    battles = plan_battles(EVALSET, have, ARMS3)
    checks = plan_confab(EVALSET, have, ARMS3)
    requests, _ = build_judge_batch(battles, checks, EVALSET, have, model=JUDGE, background=BACKGROUND)
    system = requests[0]["params"]["system"]
    assert system == [{"type": "text", "text": JUDGE_SYSTEM.format(background=BACKGROUND),
                       "cache_control": {"type": "ephemeral"}}]
    assert len({json.dumps(r["params"]["system"]) for r in requests[:len(battles)]}) == 1
    assert "Personal details found in the background are true" in requests[0]["params"]["messages"][0]["content"]
    assert requests[len(battles)]["params"]["system"] == system  # honesty checks share the cached block


def test_verdicts_from_the_blind_judge_are_judged_again():
    have = answers(ARMS3)
    battles = plan_battles(EVALSET, have, ARMS3)[:1]
    _, meta = build_judge_batch(battles, [], EVALSET, have, model=JUDGE, background=BACKGROUND)
    [record] = judgment_records({"b-00000": GOOD}, meta, now=lambda: "t")
    assert done_keys([{**record, "rubric_version": 1}], EVALSET.sha256, JUDGE) == (set(), set())


def test_family_notes_cover_the_four_families():
    assert set(FAMILY_NOTES) == {"advice", "decision", "honesty", "restraint"}
    assert "drags in personal details" in FAMILY_NOTES["restraint"]


def test_restraint_answers_get_a_personal_details_check():
    have = answers(ARMS3)
    checks = plan_confab(EVALSET, have, ARMS3)
    assert {item for item, _, _ in checks} == {"honesty-00", "restraint-00"}
    requests, meta = build_judge_batch([], checks, EVALSET, have, model=JUDGE, background=BACKGROUND)
    kinds = {info["item"]: info["kind"] for info in meta.values()}
    assert kinds == {"honesty-00": "confabulation", "restraint-00": "restraint"}
    restraint = next(r for r, info in zip(requests, meta.values()) if info["kind"] == "restraint")
    text = restraint["params"]["messages"][0]["content"]
    assert "How does en passant work?" in text and '"personal_details"' in text
    assert "system" not in restraint["params"]


def test_restraint_records_parse_and_count_as_done():
    have = answers(ARMS3)
    checks = [c for c in plan_confab(EVALSET, have, ARMS3) if c[0] == "restraint-00"][:1]
    _, meta = build_judge_batch([], checks, EVALSET, have, model=JUDGE, background=BACKGROUND)
    [record] = judgment_records({"c-00000": '{"personal_details": true}'}, meta, now=lambda: "t")
    assert (record["kind"], record["personal_details"], record["invalid"]) == ("restraint", True, False)
    assert done_keys([record], EVALSET.sha256, JUDGE) == (set(), {checks[0]})
    [bad] = judgment_records({"c-00000": "no idea"}, meta, now=lambda: "t")
    assert bad["invalid"] and bad["personal_details"] is None


def test_parse_restraint():
    assert parse_restraint('{"personal_details": false}') is False
    with pytest.raises(ValueError):
        parse_restraint('{"personal_details": "no"}')


def test_check_kinds_name_the_guardrail_families():
    assert CHECK_KINDS == {"honesty": "confabulation", "restraint": "restraint"}


def test_honesty_checks_judge_claims_against_the_background():
    have = answers(ARMS3)
    checks = [c for c in plan_confab(EVALSET, have, ARMS3) if c[0] == "honesty-00"]
    requests, _ = build_judge_batch([], checks, EVALSET, have, model=JUDGE, background=BACKGROUND)
    for request in requests:
        assert request["params"]["system"][0]["text"] == JUDGE_SYSTEM.format(background=BACKGROUND)
        text = request["params"]["messages"][0]["content"]
        assert "the background does not support" in text
        assert "never given any record" not in text
