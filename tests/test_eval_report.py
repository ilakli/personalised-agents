import math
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
    [(f"interest-{i:02d}", "interest", f"Question {i}?", []) for i in range(20)]
    + [("recall_seen-00", "recall_seen", "Recall?",
        [{"page_id": "p", "title": "Composting basics", "summary": "s"}]),
       ("recall_unseen-00", "recall_unseen", "Unseen?",
        [{"page_id": "q", "title": "Basalt", "summary": "s"}])]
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
    records = win("interest-00", "finetuned", "base") + [
        rec("interest-01", "base", "finetuned", verdict(overall="1")),
        rec("interest-01", "finetuned", "base", verdict(overall="1")),
    ]
    by_item = {o.item: o for o in outcomes_of(records)}
    first, second = by_item["interest-00"], by_item["interest-01"]
    assert (first.a, first.b) == ("base", "finetuned")
    assert first.winners["overall"] == "finetuned" and first.agreed
    assert second.winners["overall"] == "tie" and not second.agreed


def test_one_order_alone_stale_other_judge_and_invalid_are_ignored():
    records = [rec("interest-00", "base", "finetuned", verdict(overall="1"))]
    records += [rec("interest-01", "base", "finetuned", verdict(overall="1"), fp={**FP, "base": "stale"}),
                rec("interest-01", "finetuned", "base", verdict(overall="2"))]
    records += win("interest-02", "base", "finetuned")[:1] + [rec("interest-02", "finetuned", "base", None)]
    records += [{**r, "judge_model": "other"} for r in win("interest-03", "base", "finetuned")]
    assert outcomes_of(records) == []


def test_excluded_items_drop_only_finetuned_outcomes():
    records = win("interest-00", "finetuned", "base") + win("interest-00", "cheatsheet", "base")
    assert [(o.a, o.b) for o in outcomes_of(records, excluded={"interest-00"})] == [("base", "cheatsheet")]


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
    records = [r for i in range(10) for r in win(f"interest-{i:02d}", "finetuned", "base")]
    board = leaderboard(outcomes_of(records), ["base", "finetuned"])
    assert board["base"] == pytest.approx(1000)
    assert board["finetuned"] > 1000


def test_win_rate_counts_ties_as_half():
    records = (win("interest-00", "finetuned", "base") + win("interest-01", "base", "finetuned")
               + tie("interest-02", "base", "finetuned") + tie("interest-03", "base", "finetuned"))
    rate = win_rate(outcomes_of(records), "finetuned", "base")
    assert (rate.wins, rate.ties, rate.losses, rate.n) == (1, 2, 1, 4)
    assert rate.rate == 0.5
    assert win_rate([], "finetuned", "base").rate is None


def test_bootstrap_is_reproducible_and_brackets_the_estimate():
    records = [r for i in range(15) for r in win(f"interest-{i:02d}", "finetuned", "base")]
    records += [r for i in range(15, 20) for r in win(f"interest-{i:02d}", "base", "finetuned")]
    outcomes = outcomes_of(records)

    def statistic(sample):
        return {"rate": win_rate(sample, "finetuned", "base").rate}

    first = bootstrap(outcomes, statistic, samples=300, seed=1)
    assert first == bootstrap(outcomes, statistic, samples=300, seed=1)
    low, high = first["rate"]
    assert low <= 0.75 <= high and high - low < 0.6


def test_pretraining_check_ok_when_the_cheatsheet_clearly_wins_fits_you():
    records = [r for i in range(20) for r in win(f"interest-{i:02d}", "cheatsheet", "base", dims=("fits_you",))]
    ok, message = pretraining_check(outcomes_of(records), samples=200, seed=1)
    assert ok and message.startswith("OK")


def test_pretraining_check_warns_when_the_cheatsheet_does_not():
    records = [r for i in range(20) for r in tie(f"interest-{i:02d}", "base", "cheatsheet")]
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


def test_report_sections_and_summary():
    records = [r for i in range(12) for r in win(f"interest-{i:02d}", "finetuned", "base")]
    records += [r for i in range(12) for r in win(f"interest-{i:02d}", "cheatsheet", "base", dims=("fits_you",))]
    records.append({"kind": "confabulation", "evalset": EVALSET.sha256, "judge_model": JUDGE,
                    "rubric_version": RUBRIC_VERSION, "item": "recall_unseen-00", "arm": "base",
                    "fingerprint": FP["base"], "claims_recall": True, "invalid": False})
    answers = {
        ("recall_seen-00", "base"): answer("recall_seen-00", "base", "You read Composting basics."),
        ("recall_seen-00", "finetuned"): answer("recall_seen-00", "finetuned", "No idea.", truncated=True),
    }
    markdown, summary = report(records, answers, skipped={"gpt": "OPENAI_API_KEY is not set"},
                               unjudged=3, excluded={"interest-19"})
    for heading in ("## Leaderboard", "## Head-to-head", "## Fine-tuned: key matchups",
                    "## Recall", "## Health", "## Caveats"):
        assert heading in markdown
    assert "| 1 | finetuned |" in markdown
    assert "| base | 1/1 | 1/1 |" in markdown
    assert "| finetuned | 0/1 | 0/0 |" in markdown
    assert "- Battles still unjudged: 3" in markdown
    assert "- Truncated answers: finetuned 1" in markdown
    assert "(interest-19)" in markdown
    assert "- Skipped arm: gpt (OPENAI_API_KEY is not set)" in markdown
    assert summary[0].startswith("Leaderboard: finetuned")
    assert any(line.startswith("OK: the cheat sheet beats base") for line in summary)
    assert any("3 battle(s) still unjudged" in line for line in summary)


def test_identical_finetuned_answers_raise_a_warning():
    answers = {}
    for i in range(10):
        item = f"interest-{i:02d}"
        answers[(item, "base")] = answer(item, "base", "same text")
        answers[(item, "finetuned")] = answer(item, "finetuned", "same text" if i < 5 else "different")
    markdown, summary = report([], answers)
    assert "identical to base on 5 of 10" in markdown
    assert any("identical to base" in line for line in summary)


def test_no_identical_warning_when_answers_differ():
    answers = {(f"interest-{i:02d}", arm): answer(f"interest-{i:02d}", arm, f"{arm} {i}")
               for i in range(10) for arm in ("base", "finetuned")}
    assert "identical to base" not in report([], answers)[0]


def test_report_with_nothing_judged_says_so():
    markdown, summary = report([], {})
    assert "Not enough judged battles yet." in markdown
    assert summary[0] == "Leaderboard: not enough judged battles yet."
