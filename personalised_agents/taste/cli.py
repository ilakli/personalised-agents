"""The `taste` subcommand.

  taste --build    Claude writes the answer pairs you pick between -> data/taste/pool.jsonl
  taste --profile  draft the style profile from your picks (local, free)
  taste            where the picks stand

Nothing is sent to Anthropic before you confirm the estimate (or pass --yes).
An interrupted build resumes without paying twice."""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

from personalised_agents.claude_batch import AnthropicBatchClient
from personalised_agents.config import Config, MissingSecretError, load_config
from personalised_agents.curate.store import load_effective_decisions
from personalised_agents.enrich.clusters import load_clusters
from personalised_agents.evaluate.batches import clear_batch, pending_meta, run_batch
from personalised_agents.evaluate.store import append_records
from personalised_agents.taste.narrowing import axis_states, open_pairs, taste_verdicts
from personalised_agents.taste.pool import AXES, TastePaths, read_pool, write_pool
from personalised_agents.taste.profile import derive_profile, write_profile
from personalised_agents.taste.prompts import assemble_pool, build_pool_requests, estimate_pool
from personalised_agents.train.runs import LockHeld, TrainLock


def make_batch_client(config: Config) -> AnthropicBatchClient:
    return AnthropicBatchClient(poll_seconds=config.enrich.batch_poll_seconds)


def add_parser(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser("taste", help="Pick between answer styles; draft your style profile")
    parser.add_argument("--config", default="config.yaml")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--build", action="store_true", help="have Claude write the answer pairs")
    mode.add_argument("--profile", action="store_true", help="draft the style profile from your picks")
    parser.add_argument("--force", action="store_true", help="build new pairs over existing ones")
    parser.add_argument("--yes", action="store_true", help="skip the cost confirmation")
    parser.set_defaults(func=run)


def run(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    paths = TastePaths(Path(config.taste.dir))
    try:
        with TrainLock(paths.lock, process="taste") as lock:
            if lock.stale_cleared:
                print("Removed a stale lock left by a taste process that no longer exists.",
                      file=sys.stderr)
            if args.build:
                return _build(args, config, paths)
            if args.profile:
                return _profile(config, paths)
            return _status(config, paths)
    except (LockHeld, MissingSecretError, PoolUnreadable) as error:
        print(str(error), file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nInterrupted. Everything saved so far is kept, and a pending Claude batch is "
              "collected by the next run. Re-run the same command to continue.", file=sys.stderr)
        return 130


class PoolUnreadable(Exception):
    pass


def _pool(paths: TastePaths) -> list:
    try:
        return read_pool(paths.pool)
    except (ValueError, TypeError, KeyError):
        raise PoolUnreadable(f"{paths.pool} is unreadable; taste --build --force rewrites it.") from None


def _confirm(question: str) -> bool:
    try:
        answer = input(question)
    except EOFError:
        return False
    return answer.strip().lower() in ("y", "yes")


def _build(args: argparse.Namespace, config: Config, paths: TastePaths) -> int:
    t = config.taste
    pending = pending_meta(paths.state, "pool")
    if pending is None and not args.force and paths.pool.exists() and _pool(paths):
        print(f"Pairs already exist at {paths.pool}. --force builds new ones and discards your "
              "picks so far.", file=sys.stderr)
        return 1
    labels = [c.label for c in load_clusters(Path(config.enrich.corpus_dir) / "clusters.json")]
    if not labels:
        print("No interest areas yet; run enrich first.", file=sys.stderr)
        return 1
    client = make_batch_client(config)
    if pending is None:
        per_axis = math.ceil((t.narrow_per_axis + t.holdout_per_axis) * t.overgenerate)
        requests, meta = build_pool_requests(labels, per_axis=per_axis, model=t.pair_model)
        print(f"Writing {len(requests)} answer pairs with {t.pair_model} "
              f"(~${estimate_pool(len(requests), config.evaluate):.2f}).")
        print("Sends to Anthropic: the names of your interest areas (cluster labels). "
              "No pages, no history.")
        if not args.yes and not _confirm("Send? [y/N] "):
            print("Nothing sent.")
            return 0
    else:
        requests, meta = [], pending
    texts, meta = run_batch(client, paths.state, "pool", requests, meta)
    pool, rejects = assemble_pool(
        texts, meta, narrow_per_axis=t.narrow_per_axis, holdout_per_axis=t.holdout_per_axis,
        short_max_words=t.short_max_words, seed=t.seed,
    )
    write_pool(pool, paths.pool)
    paths.rejects.unlink(missing_ok=True)
    append_records(paths.rejects, rejects)
    clear_batch(paths.state, "pool")
    held = sum(1 for p in pool if p.holdout)
    print(f"Pairs: {len(pool)} written ({held} held out); {len(rejects)} rejected -> {paths.rejects}")
    quota = t.narrow_per_axis + t.holdout_per_axis
    for axis, _, _ in AXES:
        count = sum(1 for p in pool if p.axis == axis)
        if count < quota:
            print(f"Note: {axis} has only {count} pairs.")
    print("Pick between them: personalised-agents curate (taste tab)")
    return 0


def _profile(config: Config, paths: TastePaths) -> int:
    pool = _pool(paths)
    if not pool:
        print("No pairs yet; run taste --build.", file=sys.stderr)
        return 1
    verdicts = taste_verdicts(load_effective_decisions(config.enrich.decisions_path), pool)
    remaining = len(open_pairs(pool, verdicts))
    if remaining:
        print(f"{remaining} pairs still to pick (curate, taste tab).", file=sys.stderr)
        return 1
    profile = derive_profile(pool, verdicts, short_max_words=config.taste.short_max_words)
    write_profile(profile, paths.profile)
    print(profile.text)
    settled = ", ".join(f"{axis} {side}" for axis, side in profile.axes.items())
    print(f"Settled: {settled or 'nothing'}")
    capped = [axis for axis, state in axis_states(pool, verdicts).items() if state == "capped"]
    if capped:
        print(f"No clear preference: {', '.join(capped)}")
    print("Review it: personalised-agents curate (style tab)")
    return 0


def _status(config: Config, paths: TastePaths) -> int:
    pool = _pool(paths)
    if not pool:
        print("No pairs yet; run taste --build.")
        return 0
    verdicts = taste_verdicts(load_effective_decisions(config.enrich.decisions_path), pool)
    for axis, state in axis_states(pool, verdicts).items():
        pairs = [p for p in pool if p.axis == axis and not p.holdout]
        picked = sum(1 for p in pairs if p.pair_id in verdicts)
        print(f"{axis}: {state} ({picked} of {len(pairs)} picked)")
    print(f"{len(open_pairs(pool, verdicts))} pairs still to pick")
    return 0
