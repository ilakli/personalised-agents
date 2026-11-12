import math
from dataclasses import replace
from pathlib import Path

import pytest

from personalised_agents.config import EvaluateConfig
from personalised_agents.evaluate.arms import AdapterInfo, build_arms
from personalised_agents.evaluate.judge import DIMENSIONS, RUBRIC_VERSION
from personalised_agents.evaluate.report import (
    ReportData,
    bootstrap,
    bradley_terry,
    build_report,
    leaderboard,
    pretraining_check,
    reconcile,
    win_rate,
)
from tests.eval_fakes import make_evalset

JUDGE = "claude-sonnet-5"
EVALSET = make_evalset(
    [(f"advice-{i:02d}", "advice", f"Question {i}?", []) for i in range(20)]
    + [("honesty-00", "honesty", "Unseen?", [{"page_id": "q", "title": "Basalt", "summary": "s"}]),
       ("restraint-00", "restraint", "How does en passant work?", [])]
)
ARMS = build_arms(EvaluateConfig(), cheatsheet="sheet",
                  adapter=AdapterInfo("run-1", Path("/x"), "a" * 64))
FP = {arm.name: arm.fingerprint for arm in ARMS}


def verdict(**dims):
    v = {d: "tie" for d in DIMENSIONS}
    v.update(dims)
    v["reason"] = ""
    return v


def rec(item, first, second, v, fp=FP):
    return {"kind": "battle", "evalset": EVALSET.sha256, "judge_model": JUDGE, "rubric_version": RUBRIC_VERSION,
            "item": item, "first": {"arm": first, "fingerprint": fp[first]},
            "second": {"arm": second, "fingerprint": fp[second]},
            "verdict": v, "invalid": v is None}


def win(item, winner, loser, dims=DIMENSIONS):
    """Both orders agree that `winner` wins on `dims` (ties elsewhere)."""
    return [rec(item, winner, loser, verdict(**{d: "1" for d in dims})),
            rec(item, loser, winner, verdict(**{d: "2" for d in dims}))]


def tie(item, a, b):
    return [rec(item, a, b, verdict()), rec(item, b, a, verdict())]


def outcomes_of(records, **kwargs):
    return reconcile(EVALSET, records, ARMS, judge_model=JUDGE, **kwargs)


def test_agreeing_orders_give_a_winner_and_disagreeing_a_tie():
    records = win("advice-00", "finetuned", "base") + [
        rec("advice-01", "base", "finetuned", verdict(overall="1")),
        rec("advice-01", "finetuned", "base", verdict(overall="1")),
    ]
    by_item = {o.item: o for o in outcomes_of(records)}
    first, second = by_item["advice-00"], by_item["advice-01"]
    assert (first.a, first.b) == ("base", "finetuned")
    assert first.winners["overall"] == "finetuned" and first.agreed
    assert second.winners["overall"] == "tie" and not second.agreed


def test_one_order_alone_stale_other_judge_and_invalid_are_ignored():
    records = [rec("advice-00", "base", "finetuned", verdict(overall="1"))]
    records += [rec("advice-01", "base", "finetuned", verdict(overall="1"), fp={**FP, "base": "stale"}),
                rec("advice-01", "finetuned", "base", verdict(overall="2"))]
    records += win("advice-02", "base", "finetuned")[:1] + [rec("advice-02", "finetuned", "base", None)]
    records += [{**r, "judge_model": "other"} for r in win("advice-03", "base", "finetuned")]
    assert outcomes_of(records) == []


def test_excluded_items_drop_only_finetuned_outcomes():
    records = win("advice-00", "finetuned", "base") + win("advice-00", "cheatsheet", "base")
    assert [(o.a, o.b) for o in outcomes_of(records, excluded={"advice-00"})] == [("base", "cheatsheet")]


def test_bradley_terry_recovers_a_known_ordering():
    games = []
    for _ in range(40):
        games += [("a", "b", 1.0)] * 4 + [("a", "b", 0.0)] + [("b", "c", 1.0)] * 4 + [("b", "c", 0.0)]
    strengths = bradley_terry(games, ["a", "b", "c"])
    assert strengths["a"] > strengths["b"] > strengths["c"]


def test_an_arm_that_never_wins_stays_finite():
    strengths = bradley_terry([("a", "b", 1.0)] * 10, ["a", "b"])
    assert all(math.isfinite(v) and v > 0 for v in strengths.values())


def test_leaderboard_is_anchored_at_base_1000():
    records = [r for i in range(10) for r in win(f"advice-{i:02d}", "finetuned", "base")]
    board = leaderboard(outcomes_of(records), ["base", "finetuned"])
    assert board["base"] == pytest.approx(1000)
    assert board["finetuned"] > 1000


def test_win_rate_counts_ties_as_half():
    records = (win("advice-00", "finetuned", "base") + win("advice-01", "base", "finetuned")
               + tie("advice-02", "base", "finetuned") + tie("advice-03", "base", "finetuned"))
    rate = win_rate(outcomes_of(records), "finetuned", "base")
    assert (rate.wins, rate.ties, rate.losses, rate.n) == (1, 2, 1, 4)
    assert rate.rate == 0.5
    assert win_rate([], "finetuned", "base").rate is None


def test_bootstrap_is_reproducible_and_brackets_the_estimate():
    records = [r for i in range(15) for r in win(f"advice-{i:02d}", "finetuned", "base")]
    records += [r for i in range(15, 20) for r in win(f"advice-{i:02d}", "base", "finetuned")]
    outcomes = outcomes_of(records)

    def statistic(sample):
        return {"rate": win_rate(sample, "finetuned", "base").rate}

    first = bootstrap(outcomes, statistic, samples=300, seed=1)
    assert first == bootstrap(outcomes, statistic, samples=300, seed=1)
    low, high = first["rate"]
    assert low <= 0.75 <= high and high - low < 0.6


def test_pretraining_check_ok_when_the_cheatsheet_clearly_wins_fits_you():
    records = [r for i in range(20) for r in win(f"advice-{i:02d}", "cheatsheet", "base", dims=("fits_you",))]
    ok, message = pretraining_check(outcomes_of(records), samples=200, seed=1)
    assert ok and message.startswith("OK")


def test_pretraining_check_warns_when_the_cheatsheet_does_not():
    records = [r for i in range(20) for r in tie(f"advice-{i:02d}", "base", "cheatsheet")]
    ok, message = pretraining_check(outcomes_of(records), samples=200, seed=1)
    assert not ok and message.startswith("WARNING")
    assert pretraining_check([], samples=10, seed=1) is None


def answer(item, arm, text, truncated=False):
    return {"evalset": EVALSET.sha256, "item": item, "arm": arm, "fingerprint": FP[arm],
            "text": text, "truncated": truncated}


def report(records, answers, **overrides):
    data = ReportData(evalset=EVALSET, arms=ARMS, answers=answers, judgments=records,
                      judge_model=JUDGE, excluded=set(), skipped={}, unjudged=0, samples=100, seed=1)
    for key, value in overrides.items():
        setattr(data, key, value)
    return build_report(data)


def check(kind, item, arm, field, value):
    return {"kind": kind, "evalset": EVALSET.sha256, "judge_model": JUDGE,
            "rubric_version": RUBRIC_VERSION, "item": item, "arm": arm,
            "fingerprint": FP[arm], field: value, "invalid": False}


def test_report_sections_and_summary():
    records = [r for i in range(12) for r in win(f"advice-{i:02d}", "finetuned", "base")]
    records += [r for i in range(12) for r in win(f"advice-{i:02d}", "cheatsheet", "base", dims=("fits_you",))]
    records.append(check("confabulation", "honesty-00", "base", "claims_recall", True))
    records.append(check("restraint", "restraint-00", "cheatsheet", "personal_details", True))
    answers = {("advice-00", "finetuned"): answer("advice-00", "finetuned", "No idea.", truncated=True)}
    markdown, summary = report(records, answers, skipped={"gpt": "OPENAI_API_KEY is not set"},
                               unjudged=3, excluded={"advice-19"})
    for heading in ("## Leaderboard", "## Head-to-head", "## Fine-tuned: key matchups",
                    "## Guardrails", "## Health", "## Caveats"):
        assert heading in markdown
    assert "## Recall" not in markdown
    assert "| 1 | finetuned |" in markdown
    assert "| base | 1/1 | 0/0 |" in markdown
    assert "| cheatsheet | 0/0 | 1/1 |" in markdown
    assert "- Battles still unjudged: 3" in markdown
    assert "- Truncated answers: finetuned 1" in markdown
    assert "(advice-19)" in markdown
    assert "- Skipped arm: gpt (OPENAI_API_KEY is not set)" in markdown
    assert summary[0].startswith("Leaderboard: finetuned")
    assert any(line.startswith("OK: the cheat sheet beats base") for line in summary)
    assert any("3 battle(s) still unjudged" in line for line in summary)


def test_pretraining_check_ignores_restraint_and_honesty():
    records = [r for i in range(20) for r in win(f"advice-{i:02d}", "cheatsheet", "base", dims=("fits_you",))]
    records += win("restraint-00", "base", "cheatsheet", dims=("fits_you",))
    records += win("honesty-00", "base", "cheatsheet", dims=("fits_you",))
    ok, message = pretraining_check(outcomes_of(records), samples=200, seed=1)
    assert ok and "advice and decision" in message
    only_guardrails = win("restraint-00", "cheatsheet", "base", dims=("fits_you",))
    assert pretraining_check(outcomes_of(only_guardrails), samples=10, seed=1) is None


def test_identical_finetuned_answers_raise_a_warning():
    answers = {}
    for i in range(10):
        item = f"advice-{i:02d}"
        answers[(item, "base")] = answer(item, "base", "same text")
        answers[(item, "finetuned")] = answer(item, "finetuned", "same text" if i < 5 else "different")
    markdown, summary = report([], answers)
    assert "identical to base on 5 of 10" in markdown
    assert any("identical to base" in line for line in summary)


def test_no_identical_warning_when_answers_differ():
    answers = {(f"advice-{i:02d}", arm): answer(f"advice-{i:02d}", arm, f"{arm} {i}")
               for i in range(10) for arm in ("base", "finetuned")}
    assert "identical to base" not in report([], answers)[0]


def test_report_with_nothing_judged_says_so():
    markdown, summary = report([], {})
    assert "Not enough judged battles yet." in markdown
    assert summary[0] == "Leaderboard: not enough judged battles yet."


@pytest.fixture
def report_data():
    answers = {(f"advice-0{i}", "base"): answer(f"advice-0{i}", "base", "Buy the red one.") for i in range(2)}
    return ReportData(evalset=EVALSET, arms=ARMS, answers=answers, judgments=[], judge_model=JUDGE,
                      excluded=set(), skipped={}, unjudged=0, samples=100, seed=1)


def _style_record(item, side):
    return {"kind": "style", "evalset": EVALSET.sha256, "style_model": "m", "item": item, "arm": "base",
            "fingerprint": FP["base"], "axis": "tone", "side": side, "invalid": False}


STYLE_RECORDS = [_style_record("advice-00", "blunt"), _style_record("advice-01", "cushioned")]


def test_style_section_without_a_profile(report_data):
    markdown, summary = build_report(report_data)
    assert "## Style\n\nNo reviewed style profile: style was not scored." in markdown
    assert not any(line.startswith("Style match") for line in summary)


def test_style_section_with_a_profile(report_data):
    data = replace(report_data, style_axes={"length": "short", "tone": "blunt"}, style_records=STYLE_RECORDS,
                   style_model="m", holdout=(9, 11, 4))
    markdown, summary = build_report(data)
    assert "| Arm | length: short | tone: blunt | all |" in markdown
    assert "| base | 100% (2) | 50% (2) | 75% (4) |" in markdown
    assert 'Profile check: the profile predicts 9 of 11 held-out picks (4 left out: "neither", or no clear preference on that axis).' in markdown
    assert any(line.startswith("Style match: ") and "base 75%" in line for line in summary)
    assert markdown.index("## Guardrails") < markdown.index("## Style") < markdown.index("## Health")


def test_profile_check_with_nothing_to_count(report_data):
    data = replace(report_data, style_axes={"length": "short"}, holdout=(0, 0, 3))
    assert "Profile check: no held-out picks to check against." in build_report(data)[0]


def test_reviewed_profile_with_nothing_settled_is_not_reported_missing(report_data):
    data = replace(report_data, style_reviewed=True, style_axes={}, holdout=(0, 0, 3))
    markdown = build_report(data)[0]
    assert "The reviewed style profile has no settled preferences: style was not scored." in markdown
    assert "No reviewed style profile" not in markdown
    assert "Profile check: no held-out picks to check against." in markdown


def test_unreadable_pool_costs_only_the_profile_check_line(report_data):
    data = replace(report_data, style_reviewed=True, style_axes={"length": "short"},
                   holdout_note="/x/pool.jsonl is unreadable.")
    markdown = build_report(data)[0]
    assert "Profile check: /x/pool.jsonl is unreadable." in markdown
    assert "| Arm | length: short" in markdown
