"""The figure shown before anything is sent. Per-request token counts are
rough, deliberately generous guesses; the real bill depends on answer
lengths. Claude work goes through the Batches API at half price."""

from __future__ import annotations

from dataclasses import dataclass

from personalised_agents.config import EvaluateConfig

BATCH_DISCOUNT = 0.5
DRAFT_TOKENS = (700, 150)  # (input, output) per drafted question
JUDGE_TOKENS = (2500, 200)  # per battle
CONFAB_TOKENS = (700, 30)  # per confabulation check
GPT_TOKENS = (200, 3000)  # per GPT answer, reasoning included
MODAL_STARTUP_SECONDS = 300  # image pull, weight load, warm-up
MODAL_SECONDS_PER_ANSWER = 1.5


def _claude(tokens: tuple[int, int], n: int, config: EvaluateConfig) -> float:
    tokens_in, tokens_out = tokens
    per_request = (tokens_in * config.claude_price_in_per_m
                   + tokens_out * config.claude_price_out_per_m) / 1e6
    return n * per_request * BATCH_DISCOUNT


@dataclass(frozen=True)
class RunEstimate:
    modal_usd: float
    gpt_usd: float
    judge_usd: float

    @property
    def total(self) -> float:
        return self.modal_usd + self.gpt_usd + self.judge_usd


def estimate_drafting(n_requests: int, config: EvaluateConfig) -> float:
    return _claude(DRAFT_TOKENS, n_requests, config)


def estimate_run(
    *, vllm_answers: int, gpt_answers: int, battles: int, confab_checks: int, config: EvaluateConfig
) -> RunEstimate:
    modal_seconds = MODAL_STARTUP_SECONDS + vllm_answers * MODAL_SECONDS_PER_ANSWER if vllm_answers else 0
    gpt = gpt_answers * (GPT_TOKENS[0] * config.gpt_price_in_per_m
                         + GPT_TOKENS[1] * config.gpt_price_out_per_m) / 1e6
    judge = _claude(JUDGE_TOKENS, battles, config) + _claude(CONFAB_TOKENS, confab_checks, config)
    return RunEstimate(modal_seconds / 3600 * config.modal_gpu_per_hour, gpt, judge)
