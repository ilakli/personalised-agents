"""The `evaluate` subcommand (spec: 2026-10-23-evaluate-benchmark-design.md).

  evaluate --build    Claude drafts the eval set      -> data/eval/draft.yaml
  evaluate --freeze   validate your edits, lock them  -> data/eval/evalset.json
  evaluate            generate missing answers, judge new battles, report
  evaluate --report   re-render the report; no API calls
  evaluate --smoke    a few answers from the base model (and adapter) on Modal

Nothing is sent to Anthropic, Modal or OpenAI before you confirm the
estimate (or pass --yes). Every step resumes after an interruption."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from contextlib import ExitStack
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

from personalised_agents.claude_batch import AnthropicBatchClient
from personalised_agents.config import Config, MissingSecretError, load_config
from personalised_agents.curate.store import load_effective_decisions
from personalised_agents.evaluate.arms import (
    OPENAI,
    VLLM,
    AdapterInfo,
    build_arms,
    current_adapter,
    messages_for,
    strip_think,
)
from personalised_agents.evaluate.backends import (
    MODAL_SETUP_HINT,
    GenRequest,
    ModalGenerator,
    OpenAIGenerator,
    clear_modal_leftover,
    leftover_adapter,
    modal_configured,
    removal_command,
)
from personalised_agents.evaluate.batches import clear_batch, pending_meta, run_batch
from personalised_agents.evaluate.costs import estimate_drafting
from personalised_agents.evaluate.evalset import (
    Evalset,
    EvalsetError,
    FreezeError,
    build_generation_requests,
    build_manifest,
    freeze_draft,
    load_evalset,
    old_families,
    parse_generated_prompt,
    read_draft,
    render_draft,
    write_evalset,
)
from personalised_agents.evaluate.human import summarize_human_arena
from personalised_agents.evaluate.judge import (
    build_judge_batch,
    done_keys,
    judgment_records,
    plan_battles,
    plan_confab,
)
from personalised_agents.evaluate.planning import Context, load_context, plan_run
from personalised_agents.evaluate.report import ReportData, build_report
from personalised_agents.evaluate.runner import current_answers, request_seed, run_generation
from personalised_agents.evaluate.sources import FAMILIES, SourceSpec, draw_sources, load_inputs
from personalised_agents.evaluate.style import (
    build_style_batch,
    done_style,
    plan_style_checks,
    style_records,
)
from personalised_agents.evaluate.store import EvalPaths, append_records, read_records, save_state
from personalised_agents.taste.narrowing import taste_verdicts
from personalised_agents.taste.pool import TastePaths, read_pool
from personalised_agents.taste.profile import holdout_check
from personalised_agents.train.runs import LockHeld, TrainLock

SMOKE_PROMPTS = ("Say hello in five words.", "What is 2 + 2? Answer in one sentence.")


def make_batch_client(config: Config) -> AnthropicBatchClient:
    return AnthropicBatchClient(poll_seconds=config.evaluate.batch_poll_seconds)


def make_vllm_generator(config: Config, adapter: AdapterInfo | None) -> ModalGenerator:
    return ModalGenerator(
        config.evaluate, adapter,
        state_path=EvalPaths(Path(config.evaluate.eval_dir)).state,
        lora_rank=config.train.lora_r,
    )


def make_gpt_generator(config: Config) -> OpenAIGenerator:
    e = config.evaluate
    return OpenAIGenerator(e.gpt_model, e.gpt_max_output_tokens, workers=e.gpt_workers)


def add_parser(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser(
        "evaluate", help="Benchmark the fine-tuned model against base, cheat-sheet and GPT arms"
    )
    parser.add_argument("--config", default="config.yaml")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--build", action="store_true", help="draft the eval set with Claude")
    mode.add_argument("--freeze", action="store_true", help="validate the edited draft and freeze it")
    mode.add_argument("--report", action="store_true", help="re-render the report; no API calls")
    mode.add_argument("--smoke", action="store_true", help="check the Modal setup (a few cents)")
    parser.add_argument("--force", action="store_true", help="rebuild or re-freeze over existing files")
    parser.add_argument("--yes", action="store_true", help="skip the cost confirmation")
    parser.add_argument(
        "--claude-judge",
        action="store_true",
        help="opt into legacy automated Claude judging (default is blind human judging in curate)",
    )
    parser.set_defaults(func=run)


def run(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    if getattr(args, "claude_judge", False):
        config = replace(config, evaluate=replace(config.evaluate, judge_mode="claude"))
    paths = EvalPaths(Path(config.evaluate.eval_dir))
    try:
        with TrainLock(paths.lock, process="evaluate") as lock:
            if lock.stale_cleared:
                print("Removed a stale lock left by an evaluate process that no longer exists.",
                      file=sys.stderr)
            if args.build:
                return _build(args, config, paths)
            if args.freeze:
                return _freeze(args, config, paths)
            if args.report:
                return _report_only(config, paths)
            if args.smoke:
                return _smoke(args, config, paths)
            return _evaluate(args, config, paths)
    except (LockHeld, MissingSecretError) as error:
        print(str(error), file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nInterrupted. Everything saved so far is kept, and a pending Claude batch is "
              "collected by the next run. Re-run the same command to continue.", file=sys.stderr)
        return 130


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _confirm(question: str) -> bool:
    try:
        answer = input(question)
    except EOFError:
        return False
    return answer.strip().lower() in ("y", "yes")


def _inputs(config: Config):
    return load_inputs(config.enrich.corpus_dir, config.enrich.decisions_path,
                       holdout_fraction=config.synthesize.holdout_fraction)


# -- build and freeze ----------------------------------------------------------

def _build(args: argparse.Namespace, config: Config, paths: EvalPaths) -> int:
    e = config.evaluate
    pending = pending_meta(paths.state, "build")
    existing = [p for p in (paths.draft, paths.evalset) if p.exists()]
    if pending is None and existing and not args.force:
        print(f"{existing[0]} already exists; --force drafts again (a frozen set stays until "
              "you re-freeze with --force).", file=sys.stderr)
        return 1
    client = make_batch_client(config)
    inputs = _inputs(config)
    if not inputs.global_narrative:
        print("No reviewed global narrative: run `enrich --intent`, review it in the curate "
              "intent tab, then build again.", file=sys.stderr)
        return 1
    if pending is None:
        specs, shortfall = draw_sources(inputs, counts=e.family_counts, seed=e.seed,
                                        unseen_max_similarity=e.unseen_max_similarity)
        for family, short in shortfall.items():
            wanted = e.family_counts[family]
            print(f"Note: {family} has {wanted - short} of {wanted} items (not enough source pages).")
        requests = build_generation_requests(specs, inputs, model=e.generator_model)
        print(f"Drafting {len(requests)} questions with {e.generator_model} "
              f"(~${estimate_drafting(len(requests), e):.2f}).")
        print("Sends to Anthropic: titles and summaries of the source pages, cluster labels and "
              "your reviewed narratives (for decision questions).")
        if not args.yes and not _confirm("Send? [y/N] "):
            print("Nothing sent.")
            return 0
        meta = {spec.id: spec.to_dict() for spec in specs}
    else:
        requests, meta = [], pending
    texts, meta = run_batch(client, paths.state, "build", requests, meta)
    drafted, failed = [], 0
    for spec in (SourceSpec.from_dict(entry) for entry in meta.values()):
        try:
            drafted.append((spec, parse_generated_prompt(texts[spec.id])))
        except (KeyError, ValueError):
            failed += 1
    paths.root.mkdir(parents=True, exist_ok=True)
    paths.draft.write_text(render_draft(drafted, inputs), encoding="utf-8")
    manifest = build_manifest([spec for spec, _ in drafted], inputs, seed=e.seed,
                              holdout_fraction=config.synthesize.holdout_fraction)
    paths.manifest.write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    clear_batch(paths.state, "build")
    dropped = f" ({failed} reply(ies) unusable and dropped)" if failed else ""
    print(f"Wrote {len(drafted)} draft questions to {paths.draft}{dropped}.")
    print("Edit it (delete or reword items), then run `personalised-agents evaluate --freeze`.")
    return 0


def _freeze(args: argparse.Namespace, config: Config, paths: EvalPaths) -> int:
    if not paths.draft.exists() or not paths.manifest.exists():
        print("No draft yet: run `personalised-agents evaluate --build` first.", file=sys.stderr)
        return 1
    if paths.evalset.exists() and not args.force:
        print(f"{paths.evalset} is already frozen; --force re-freezes it (answers and verdicts "
              "for the old set stop counting).", file=sys.stderr)
        return 1
    e = config.evaluate
    try:
        manifest = json.loads(paths.manifest.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        print(f"{paths.manifest.name} is unreadable ({error}); run `evaluate --build --force` "
              "to draft again.", file=sys.stderr)
        return 1
    try:
        payload = freeze_draft(
            read_draft(paths.draft), manifest, _inputs(config),
            min_per_family=e.min_per_family, unseen_max_similarity=e.unseen_max_similarity,
            holdout_fraction=config.synthesize.holdout_fraction, frozen_at=_now(),
        )
    except FreezeError as error:
        print(f"Cannot freeze {paths.draft}:", file=sys.stderr)
        for problem in error.problems:
            print(f"  {problem}", file=sys.stderr)
        return 1
    write_evalset(payload, paths.evalset)
    counts = Counter(item["family"] for item in payload["items"])
    breakdown = ", ".join(f"{family} {counts[family]}" for family in FAMILIES)
    print(f"Frozen {len(payload['items'])} items ({breakdown}); eval set {payload['sha256'][:12]}.")
    print("Next: personalised-agents evaluate")
    return 0


# -- running -------------------------------------------------------------------

def _load_evalset(paths: EvalPaths) -> Evalset | None:
    try:
        evalset = load_evalset(paths.evalset)
    except FileNotFoundError:
        print("No frozen eval set: run `evaluate --build`, edit data/eval/draft.yaml, then "
              "`evaluate --freeze`.", file=sys.stderr)
    except EvalsetError as error:
        print(str(error), file=sys.stderr)
    else:
        old = old_families(evalset)
        if not old:
            return evalset
        print(f"The eval set was frozen with old question families ({', '.join(old)}) that this "
              "version no longer judges. Draft a new one: `evaluate --build --force`, edit "
              "data/eval/draft.yaml, then `evaluate --freeze --force`.", file=sys.stderr)
    return None


def _evaluate(args: argparse.Namespace, config: Config, paths: EvalPaths) -> int:
    e = config.evaluate
    evalset = _load_evalset(paths)
    if evalset is None:
        return 1
    if evalset.holdout_fraction != config.synthesize.holdout_fraction:
        print(f"synthesize.holdout_fraction is {config.synthesize.holdout_fraction} but the eval "
              f"set was frozen with {evalset.holdout_fraction}: the train/held-out split has "
              "moved, so held-out questions may now be in training. Restore "
              f"{evalset.holdout_fraction}, or rebuild and re-freeze the eval set.", file=sys.stderr)
        return 1
    clear_modal_leftover(paths.state)
    run = plan_run(config, paths, evalset,
                   gpt_available=bool(os.environ.get("OPENAI_API_KEY", "").strip()))
    ctx, plan, battles, checks = run.ctx, run.plan, run.battles, run.checks
    needs_claude = bool(
        (e.judge_mode == "claude" and (battles or checks or run.pending_judge))
        or run.style_checks
        or run.pending_style
    )
    client = make_batch_client(config) if needs_claude else None
    if run.vllm_count and not modal_configured():
        print(MODAL_SETUP_HINT, file=sys.stderr)
        return 1

    for name, reason in ctx.skipped.items():
        print(f"Skipping the {name} arm: {reason}.")
    if ctx.contamination_note:
        print(f"Note: {ctx.contamination_note}.")
    if ctx.excluded:
        print(f"{len(ctx.excluded)} question(s) closely match a training question and are left "
              "out of the fine-tuned arm's battles.")
    if run.has_work:
        estimate = run.estimate
        print(f"Eval set {evalset.sha256[:12]}: {len(evalset.items)} questions.")
        for name, requests in plan.items():
            print(f"  generate {len(requests):>4} answers: {name}")
        if e.judge_mode == "claude":
            print(f"  judge    {len(battles):>4} battles + {len(checks)} yes/no checks ({e.judge_model})")
        else:
            print("  judge    blind human arena in `curate` (`arena` tab; $0 Anthropic judge)")
        if run.style_checks:
            print(f"  score    {len(run.style_checks):>4} style checks ({e.style_model})")
        print(f"Cost: ~${estimate.total:.2f} (Modal ~${estimate.modal_usd:.2f}, OpenAI "
              f"~${estimate.gpt_usd:.2f}, Claude ~${estimate.judge_usd + estimate.style_usd:.2f}; "
              "an estimate)")
        destinations = []
        if run.vllm_count:
            extra = "".join([", the cheat sheet" if "cheatsheet" in plan else "",
                             ", your adapter (deleted after the run)" if "finetuned" in plan else ""])
            destinations.append(f"Modal: questions{extra}")
        if run.gpt_count:
            destinations.append("OpenAI: questions")
        if battles or checks:
            destinations.append("Anthropic: questions, ground truth, answers and your profile and "
                                "narratives (the judge's background)")
        elif run.style_checks:
            destinations.append("Anthropic: questions and answers (style checks)")
        if destinations:
            print("Sends to " + "; ".join(destinations) + ".")
        if run.pending_judge or run.pending_style:
            print("Also collecting the Claude batch an interrupted run left pending "
                  "(already paid for).")
        if not args.yes and not _confirm("Go ahead? [y/N] "):
            print("Nothing sent.")
            return 0
    elif run.pending_judge or run.pending_style:
        print("Collecting the Claude batch an interrupted run left pending (already paid for).")
    else:
        print("Nothing new to generate or judge.")

    if plan:
        _generate(config, paths, evalset, ctx, plan)
    if e.judge_mode == "claude":
        _judge(client, config, paths, evalset, ctx)
    if client is not None:
        _style(client, config, paths, evalset, ctx)
    return _write_report(config, paths, evalset, ctx)


def _generate(config: Config, paths: EvalPaths, evalset: Evalset, ctx: Context, plan: dict) -> None:
    by_name = {arm.name: arm for arm in ctx.arms}
    with ExitStack() as stack:
        generators = {}
        if any(by_name[name].backend == VLLM for name in plan):
            adapter = ctx.adapter if "finetuned" in plan else None
            generators[VLLM] = stack.enter_context(make_vllm_generator(config, adapter))
        if "gpt" in plan:
            generators[OPENAI] = make_gpt_generator(config)
        missing = run_generation(
            plan, ctx.arms, generators, evalset_sha=evalset.sha256, answers_path=paths.answers,
            chunk_size=config.evaluate.chunk_size, now=_now,
        )
    for name, count in missing.items():
        print(f"{count} {name} answer(s) still missing; re-run `evaluate` to retry.")


def _judge(client, config: Config, paths: EvalPaths, evalset: Evalset, ctx: Context) -> None:
    """Collect a batch an interrupted run left pending, then judge whatever
    is still unjudged — at most one new batch per run."""
    e = config.evaluate
    for _ in range(2):
        pending = pending_meta(paths.state, "judge")
        if pending is None:
            answers = current_answers(read_records(paths.answers), evalset.sha256, ctx.arms)
            done_battles, done_checks = done_keys(read_records(paths.judgments), evalset.sha256,
                                                  e.judge_model)
            battles = plan_battles(evalset, answers, ctx.arms,
                                   excluded={"finetuned": ctx.excluded}, done=done_battles)
            checks = plan_confab(evalset, answers, ctx.arms, done=done_checks)
            if not battles and not checks:
                return
            requests, meta = build_judge_batch(battles, checks, evalset, answers, model=e.judge_model,
                                              background=ctx.background)
        else:
            requests, meta = [], pending
        texts, meta = run_batch(client, paths.state, "judge", requests, meta)
        append_records(paths.judgments, judgment_records(texts, meta, now=_now))
        clear_batch(paths.state, "judge")
        if pending is None:
            return


def _style(client, config: Config, paths: EvalPaths, evalset: Evalset, ctx: Context) -> None:
    """Collect a pending style batch, then check whatever is still unchecked."""
    e = config.evaluate
    axes = ctx.style.axes if ctx.style else {}
    for _ in range(2):
        pending = pending_meta(paths.state, "style")
        if pending is None:
            answers = current_answers(read_records(paths.answers), evalset.sha256, ctx.arms)
            done = done_style(read_records(paths.style), evalset.sha256, e.style_model)
            checks = plan_style_checks(evalset, answers, ctx.arms, axes, done=done)
            if not checks:
                return
            requests, meta = build_style_batch(checks, evalset, answers, model=e.style_model)
        else:
            requests, meta = [], pending
        texts, meta = run_batch(client, paths.state, "style", requests, meta)
        append_records(paths.style, style_records(texts, meta, now=_now))
        clear_batch(paths.state, "style")
        if pending is None:
            return


def _write_report(config: Config, paths: EvalPaths, evalset: Evalset, ctx: Context) -> int:
    e = config.evaluate
    answers = current_answers(read_records(paths.answers), evalset.sha256, ctx.arms)
    judgments = read_records(paths.judgments)
    unjudged = 0
    if e.judge_mode == "claude":
        done_battles, _ = done_keys(judgments, evalset.sha256, e.judge_model)
        unjudged = len(plan_battles(evalset, answers, ctx.arms,
                                    excluded={"finetuned": ctx.excluded}, done=done_battles))
    decisions = load_effective_decisions(config.enrich.decisions_path)
    human_arena = summarize_human_arena(evalset, ctx.arms, answers, decisions)
    axes = ctx.style.axes if ctx.style else {}
    holdout, holdout_note = None, None
    if ctx.style:
        pool_path = TastePaths(Path(config.taste.dir)).pool
        try:
            pool = read_pool(pool_path)
        except (ValueError, TypeError, KeyError):
            holdout_note = f"{pool_path} is unreadable."
        else:
            holdout = holdout_check(pool, taste_verdicts(decisions, pool), axes)
    markdown, summary = build_report(ReportData(
        evalset=evalset, arms=ctx.arms, answers=answers, judgments=judgments,
        judge_model=e.judge_model, excluded=ctx.excluded, skipped=ctx.skipped,
        unjudged=unjudged, contamination_note=ctx.contamination_note, seed=e.seed,
        style_axes=axes, style_records=read_records(paths.style), style_model=e.style_model,
        short_max_words=config.taste.short_max_words, holdout=holdout,
        holdout_note=holdout_note, style_reviewed=ctx.style is not None,
        judge_mode=e.judge_mode, human_arena=human_arena,
    ))
    paths.root.mkdir(parents=True, exist_ok=True)
    paths.report.write_text(markdown, encoding="utf-8")
    for line in summary:
        print(line)
    print(f"Report: {paths.report}")
    return 0


def _report_only(config: Config, paths: EvalPaths) -> int:
    name = leftover_adapter(paths.state)
    if name:
        print(f"Note: an adapter from an earlier run is still on Modal ({name}); the next "
              f"`evaluate` deletes it, or delete it yourself: {removal_command(name)}")
    evalset = _load_evalset(paths)
    if evalset is None:
        return 1
    return _write_report(config, paths, evalset, load_context(config, evalset))


def _smoke(args: argparse.Namespace, config: Config, paths: EvalPaths) -> int:
    e = config.evaluate
    if not modal_configured():
        print(MODAL_SETUP_HINT, file=sys.stderr)
        return 1
    clear_modal_leftover(paths.state)
    adapter, _ = current_adapter(config.train.models_path)
    arms = {arm.name: arm for arm in build_arms(e, cheatsheet="", adapter=adapter)}
    names = ["base"] + (["finetuned"] if adapter is not None else [])
    print(f"Smoke test: {len(SMOKE_PROMPTS) * len(names)} answers from {e.hf_repo} on Modal "
          f"({e.modal_gpu}); a few cents.")
    print("Sends to Modal: two test questions"
          + (" and your adapter (deleted after the run)." if adapter else "."))
    if not args.yes and not _confirm("Go ahead? [y/N] "):
        print("Nothing sent.")
        return 0
    results = {}
    with make_vllm_generator(config, adapter) as generator:
        for name in names:
            requests = [
                GenRequest(f"smoke-{i}|{name}", tuple(messages_for(arms[name], prompt)),
                           request_seed(f"smoke-{i}"), name == "finetuned")
                for i, prompt in enumerate(SMOKE_PROMPTS)
            ]
            for result in generator.generate(requests):
                results[result.key] = result
    ok = True
    for name in names:
        for i in range(len(SMOKE_PROMPTS)):
            result = results.get(f"smoke-{i}|{name}")
            text = strip_think(result.text) if result and not result.error else ""
            print(f"[{name}] {text!r}" + (" (truncated)" if result and result.truncated else ""))
            if not text:
                ok = False
    if adapter is not None and all(
        results.get(f"smoke-{i}|base") and results.get(f"smoke-{i}|finetuned")
        and results[f"smoke-{i}|base"].text == results[f"smoke-{i}|finetuned"].text
        for i in range(len(SMOKE_PROMPTS))
    ):
        print("The adapter changed nothing: the fine-tuned answers equal base's, so vLLM is "
              "probably not applying the LoRA (see evaluate/vllm_side.py).", file=sys.stderr)
        ok = False
    save_state(paths.smoke, {
        "passed": ok,
        "adapter_sha256": adapter.sha256 if adapter is not None else None,
        "at": _now(),
    })
    print("Smoke test passed." if ok else "Smoke test failed.")
    return 0 if ok else 1
