import pytest

from personalised_agents.config import EvaluateConfig
from personalised_agents.evaluate.costs import estimate_drafting, estimate_run

CONFIG = EvaluateConfig()


def test_no_work_costs_nothing():
    estimate = estimate_run(vllm_answers=0, gpt_answers=0, battles=0, confab_checks=0, config=CONFIG)
    assert estimate.total == 0


def test_a_full_benchmark_estimate():
    estimate = estimate_run(vllm_answers=360, gpt_answers=120, battles=1440, confab_checks=80, config=CONFIG)
    assert estimate.modal_usd == pytest.approx((300 + 360 * 1.5) / 3600 * 0.80)
    assert estimate.gpt_usd == pytest.approx(120 * (200 * 2 + 3000 * 10) / 1e6)
    judge = (1440 * (2500 * 2 + 200 * 10) + 80 * (700 * 2 + 30 * 10)) / 1e6 * 0.5
    assert estimate.judge_usd == pytest.approx(judge)
    assert estimate.total == pytest.approx(estimate.modal_usd + estimate.gpt_usd + judge)


def test_drafting_estimate():
    assert estimate_drafting(180, CONFIG) == pytest.approx(180 * (700 * 2 + 150 * 10) / 1e6 * 0.5)
