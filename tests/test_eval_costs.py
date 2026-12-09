import pytest

from personalised_agents.config import EvaluateConfig
from personalised_agents.evaluate.costs import BACKGROUND_FACTOR, estimate_drafting, estimate_run

CONFIG = EvaluateConfig()


def test_no_work_costs_nothing():
    estimate = estimate_run(vllm_answers=0, gpt_answers=0, battles=0, confab_checks=0, config=CONFIG)
    assert estimate.total == 0


def test_a_full_benchmark_estimate():
    estimate = estimate_run(vllm_answers=360, gpt_answers=120, battles=1440, confab_checks=80, config=CONFIG)
    assert estimate.modal_usd == pytest.approx((300 + 360 * 1.5) / 3600 * 2.50)
    assert estimate.gpt_usd == pytest.approx(120 * (200 * 2 + 3000 * 10) / 1e6)
    judge = (1440 * (2500 * 2 + 200 * 10) + 80 * (700 * 2 + 30 * 10)) / 1e6 * 0.5
    assert estimate.judge_usd == pytest.approx(judge)
    assert estimate.total == pytest.approx(estimate.modal_usd + estimate.gpt_usd + judge)


def test_drafting_estimate():
    assert estimate_drafting(180, CONFIG) == pytest.approx(180 * (700 * 2 + 150 * 10) / 1e6 * 0.5)


def test_the_judges_cached_background_is_priced_per_battle():
    plain = estimate_run(vllm_answers=0, gpt_answers=0, battles=100, confab_checks=10, config=CONFIG)
    with_background = estimate_run(vllm_answers=0, gpt_answers=0, battles=100, confab_checks=10,
                                   config=CONFIG, background_tokens=6000)
    extra = 100 * 6000 * BACKGROUND_FACTOR * 2 / 1e6 * 0.5
    assert with_background.judge_usd == pytest.approx(plain.judge_usd + extra)
    assert 0.1 < BACKGROUND_FACTOR < 1.25  # mostly cache reads, some writes


def test_style_checks_are_priced_on_the_small_model():
    estimate = estimate_run(vllm_answers=0, gpt_answers=0, battles=0, confab_checks=0, config=EvaluateConfig(),
                            style_checks=1000)
    assert estimate.style_usd == 1000 * (600 * 0.10 + 15 * 0.50) / 1e6 * 0.5
    assert estimate.total == estimate.style_usd
