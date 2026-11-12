"""The `export` subcommand: reviewed candidates -> sft_dataset.jsonl (what
train uploads to Together) + preferences.jsonl (captured, never uploaded)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from personalised_agents.config import load_config
from personalised_agents.curate.store import load_effective_decisions
from personalised_agents.export.exporter import ExportResult, select, write_dataset, write_preferences
from personalised_agents.synthesize.candidates import read_candidates
from personalised_agents.synthesize.inputs import load_bundle, vetoed_page_ids
from personalised_agents.taste.pool import TastePaths, read_pool
from personalised_agents.taste.profile import taste_preferences


def add_parser(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser(
        "export", help="Apply review decisions; write the final training dataset"
    )
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--candidates", default=None)
    parser.add_argument("--decisions", default="data/decisions.jsonl")
    parser.add_argument("--corpus-dir", default="data/corpus")
    parser.add_argument("--dataset", default=None)
    parser.add_argument("--preferences", default=None)
    parser.set_defaults(func=run)


def select_from_files(
    candidates_path: str | Path,
    corpus_dir: str | Path,
    decisions_path: str | Path,
    *,
    holdout_fraction: float,
) -> ExportResult | None:
    """What export would keep, edit, drop or still need reviewed — read from
    the files, written nowhere. Also used by `personalised-agents status`."""
    candidates = read_candidates(candidates_path)
    if not candidates:
        return None
    bundle = load_bundle(corpus_dir, decisions_path, holdout_fraction=holdout_fraction)
    pages_by_id = {p.page_id: p for p in bundle.pages}
    veto_ids = vetoed_page_ids(corpus_dir, decisions_path)
    narratives = list(bundle.cluster_narratives.values())
    if bundle.global_narrative:
        narratives.append(bundle.global_narrative)
    decisions = load_effective_decisions(decisions_path)
    return select(candidates, decisions, pages_by_id, vetoed_page_ids=veto_ids, narratives=narratives)


def run(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    synth = config.synthesize
    candidates_path = Path(args.candidates or synth.candidates_path)
    result = select_from_files(candidates_path, args.corpus_dir, args.decisions,
                               holdout_fraction=synth.holdout_fraction)
    if result is None:
        print(f"No candidates at {candidates_path}; run synthesize first.", file=sys.stderr)
        return 1

    dataset_path = Path(args.dataset or synth.dataset_path)
    preferences_path = Path(args.preferences or synth.preferences_path)
    n_data = write_dataset(result.dataset, dataset_path)
    pool_path = TastePaths(Path(config.taste.dir)).pool
    try:
        taste_rows = taste_preferences(read_pool(pool_path), load_effective_decisions(args.decisions))
    except (ValueError, TypeError, KeyError):
        print(f"{pool_path} is unreadable; no taste rows were written. "
              "taste --build --force rewrites it.", file=sys.stderr)
        taste_rows = []
    n_pref = write_preferences([*result.preferences, *taste_rows], preferences_path)

    c = result.counts
    print(
        f"Dataset: {n_data} examples -> {dataset_path} "
        f"(keeps {c['explicit_keep']}, edits {c['edited']}, auto {c['auto_accepted']})"
    )
    print(
        f"Preferences: {n_pref} -> {preferences_path} "
        f"({len(taste_rows)} from taste picks; local only; never uploaded)"
    )
    if c["veto_dropped"]:
        print(f"{c['veto_dropped']} candidates grounded on vetoed pages were excluded.", file=sys.stderr)
    if c["bounced_edits"]:
        print(f"{c['bounced_edits']} edited examples failed re-validation and were excluded.", file=sys.stderr)
    if c["needs_review"]:
        print(
            f"{c['needs_review']} flagged candidates are still unreviewed — "
            "they were EXCLUDED. Review them: personalised-agents curate",
            file=sys.stderr,
        )
    return 0
