"""What an `evaluate` run would do, without doing it: the arms, which
answers are missing, which battles and yes/no checks are unjudged, what is
already in flight, and the estimate. Shared by the evaluate CLI and
`personalised-agents status`."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from personalised_agents.config import Config
from personalised_agents.curate.store import load_effective_decisions
from personalised_agents.evaluate.arms import (
    VLLM,
    AdapterInfo,
    Arm,
    build_arms,
    background_text,
    cheatsheet_text,
    current_adapter,
)
from personalised_agents.evaluate.backends import GenRequest
from personalised_agents.evaluate.batches import pending_meta
from personalised_agents.evaluate.costs import RunEstimate, estimate_run
from personalised_agents.evaluate.evalset import Evalset
from personalised_agents.evaluate.judge import (
    Battle,
    done_keys,
    pending_keys,
    plan_battles,
    plan_confab,
)
from personalised_agents.evaluate.style import (
    StyleCheck,
    done_style,
    pending_style,
    plan_style_checks,
)
from personalised_agents.evaluate.runner import (
    contaminated_items,
    current_answers,
    plan_generation,
    read_user_turns,
    training_files,
)
from personalised_agents.evaluate.sources import load_inputs
from personalised_agents.evaluate.store import EvalPaths, read_records
from personalised_agents.taste.pool import TastePaths
from personalised_agents.taste.profile import StyleProfile, effective_style


@dataclass
class Context:
    arms: list[Arm]
    adapter: AdapterInfo | None
    skipped: dict[str, str]
    excluded: set[str]
    contamination_note: str | None
    background: str = ""  # what the cheat sheet tells the model; the judge's ground truth
    style: StyleProfile | None = None  # told to the cheat sheet only, never to the judge


def load_context(config: Config, evalset: Evalset) -> Context:
    inputs = load_inputs(config.enrich.corpus_dir, config.enrich.decisions_path,
                         holdout_fraction=config.synthesize.holdout_fraction)
    sources = (inputs.profile, inputs.cluster_narratives, inputs.cluster_labels, inputs.global_narrative)
    style = effective_style(TastePaths(Path(config.taste.dir)),
                            load_effective_decisions(config.enrich.decisions_path))
    sheet = cheatsheet_text(*sources, style=style.text if style else None)
    adapter, reason = current_adapter(config.train.models_path)
    arms = build_arms(config.evaluate, cheatsheet=sheet, adapter=adapter)
    skipped = {"finetuned": reason} if adapter is None else {}
    excluded: set[str] = set()
    note = None
    if adapter is not None:
        files = training_files(config.train.models_dir, adapter.run_id)
        if files:
            excluded = contaminated_items(evalset, read_user_turns(files),
                                          config.evaluate.contamination_threshold)
        else:
            note = f"contamination check skipped: no train.jsonl for run {adapter.run_id}"
    return Context(arms, adapter, skipped, excluded, note, background_text(*sources), style)


@dataclass
class RunPlan:
    evalset: Evalset
    ctx: Context
    answers: dict
    plan: dict[str, list[GenRequest]]
    battles: list[Battle]
    checks: list[tuple[str, str, str]]
    pending_judge: dict
    style_checks: list[StyleCheck]
    pending_style: dict
    vllm_count: int
    gpt_count: int
    estimate: RunEstimate

    @property
    def has_work(self) -> bool:
        return bool(self.plan or self.battles or self.checks or self.style_checks)


def plan_run(config: Config, paths: EvalPaths, evalset: Evalset, *, gpt_available: bool) -> RunPlan:
    e = config.evaluate
    ctx = load_context(config, evalset)
    if not gpt_available:
        ctx.skipped["gpt"] = "OPENAI_API_KEY is not set"
    by_name = {arm.name: arm for arm in ctx.arms}
    answers = current_answers(read_records(paths.answers), evalset.sha256, ctx.arms)
    plan = plan_generation(evalset, ctx.arms, answers, skip=set(ctx.skipped))
    vllm_count = sum(len(r) for name, r in plan.items() if by_name[name].backend == VLLM)
    gpt_count = len(plan.get("gpt", []))

    projected = dict(answers)
    for name, requests in plan.items():
        for request in requests:
            projected[(request.key.split("|", 1)[0], name)] = {"text": ""}
    if e.judge_mode == "claude":
        done_battles, done_checks = done_keys(read_records(paths.judgments), evalset.sha256, e.judge_model)
        # A batch an interrupted run left pending is already paid for: collect it,
        # never re-plan or re-price it.
        pending_judge = pending_meta(paths.state, "judge") or {}
        in_flight_battles, in_flight_checks = pending_keys(pending_judge)
        battles = plan_battles(evalset, projected, ctx.arms, excluded={"finetuned": ctx.excluded},
                               done=done_battles | in_flight_battles)
        checks = plan_confab(evalset, projected, ctx.arms, done=done_checks | in_flight_checks)
    else:
        pending_judge = {}
        battles = []
        checks = []
    axes = ctx.style.axes if ctx.style else {}
    done = done_style(read_records(paths.style), evalset.sha256, e.style_model)
    pending_style_meta = pending_meta(paths.state, "style") or {}
    # Answers still to be generated count too (placeholder text), so the run shows its full cost.
    coming = {**answers, **{(request.key.split("|", 1)[0], name): {"text": "(to be generated)"}
                            for name, requests in plan.items() for request in requests}}
    style_checks = plan_style_checks(evalset, coming, ctx.arms, axes,
                                     done=done | pending_style(pending_style_meta))
    estimate = estimate_run(vllm_answers=vllm_count, gpt_answers=gpt_count,
                            battles=len(battles), confab_checks=len(checks), config=e,
                            style_checks=len(style_checks),
                            background_tokens=len(ctx.background) // 4)  # ~4 characters a token
    return RunPlan(evalset, ctx, answers, plan, battles, checks, pending_judge,
                   style_checks, pending_style_meta, vllm_count, gpt_count, estimate)
