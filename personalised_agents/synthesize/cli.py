"""The `synthesize` subcommand: corpus → validated training candidates.
Requires ANTHROPIC_API_KEY (checked before any work); writes
sft_candidates.jsonl, synth_rejects.jsonl and holdout.json."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from personalised_agents.claude_batch import AnthropicBatchClient
from personalised_agents.config import Config, MissingSecretError, load_config
from personalised_agents.curate.store import load_effective_decisions
from personalised_agents.enrich.intent import read_intent, undecided_intent
from personalised_agents.synthesize.candidates import make_candidate, write_candidates
from personalised_agents.synthesize.generic import default_fetch_text, load_generic_examples
from personalised_agents.extract.records import read_jsonl
from personalised_agents.synthesize.inputs import load_bundle, snapshot_month, write_holdout
from personalised_agents.synthesize.prompts import build_requests, mix_counts, parse_example
from personalised_agents.taste.pool import TastePaths
from personalised_agents.taste.profile import effective_style
from personalised_agents.synthesize.validate import personal_terms, validate_example

FETCH_GENERIC = default_fetch_text


def make_batch_client(config: Config) -> AnthropicBatchClient:
    return AnthropicBatchClient(poll_seconds=config.enrich.batch_poll_seconds)


def add_parser(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser(
        "synthesize", help="Generate corpus-grounded training candidates with Claude"
    )
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--corpus-dir", default="data/corpus")
    parser.add_argument("--decisions", default="data/decisions.jsonl")
    parser.add_argument("--out", default=None)
    parser.add_argument("--rejects", default=None)
    parser.add_argument("--holdout", default=None)
    parser.set_defaults(func=run)


def run(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    synth = config.synthesize
    out_path = Path(args.out or synth.candidates_path)
    rejects_path = Path(args.rejects or synth.rejects_path)
    holdout_path = Path(args.holdout or synth.holdout_path)

    try:
        client = make_batch_client(config)
    except MissingSecretError as error:
        print(str(error), file=sys.stderr)
        return 1

    corpus_dir = Path(args.corpus_dir)
    if not (corpus_dir / "pages").exists():
        print(f"No corpus at {corpus_dir}; run enrich --confirmed first.", file=sys.stderr)
        return 1
    bundle = load_bundle(corpus_dir, args.decisions, holdout_fraction=synth.holdout_fraction)
    if not bundle.pages:
        print("Corpus has no usable pages after vetoes/holdout.", file=sys.stderr)
        return 1
    undecided = undecided_intent(
        read_intent(corpus_dir / "intent.jsonl"), load_effective_decisions(args.decisions)
    )
    if undecided:
        print(
            f"{len(undecided)} intent record{'s are' if len(undecided) != 1 else ' is'} undecided; "
            "review them first: personalised-agents curate (intent tab).",
            file=sys.stderr,
        )
        return 1
    write_holdout(bundle.holdout_ids, holdout_path)

    history_path = Path(config.extract.output_path)
    snapshot = (snapshot_month(read_jsonl(history_path)) if history_path.exists() else None) \
        or "the end of the data"
    profile = effective_style(TastePaths(Path(config.taste.dir)), load_effective_decisions(args.decisions))
    if profile:
        n = len(profile.axes)
        print(f"Style profile applied ({n} settled {'axis' if n == 1 else 'axes'}).")
    else:
        print("No reviewed style profile: examples are written without one.")
    short_ok = bool(profile and profile.axes.get("length") == "short")
    counts = mix_counts(synth.total_examples, synth)
    requests, grounding_map, narrative_map = build_requests(
        bundle, counts,
        model=synth.synthesis_model, seed=synth.seed, snapshot=snapshot,
        style=profile.text if profile else None,
    )
    situated = sum(1 for n in narrative_map.values() if n)
    if situated:
        print(
            f"Intent narratives attached to {situated} of {len(requests)} requests "
            f"({len(bundle.cluster_narratives)} cluster + {'1' if bundle.global_narrative else '0'} global). "
            "Regenerated examples get new ids, so this is a fresh review pass."
        )
    print(f"Submitting {len(requests)} generation requests...")
    results = client.run(requests)

    pages_by_id = {p.page_id: p for p in bundle.pages}
    terms = personal_terms(bundle.pages, [*bundle.cluster_narratives.values(),
                                          *([bundle.global_narrative] if bundle.global_narrative else [])],
                           labels=list(bundle.cluster_labels.values()))
    rejects_path.parent.mkdir(parents=True, exist_ok=True)
    candidates = []
    rejected = 0
    with rejects_path.open("w", encoding="utf-8") as rejects:
        for custom_id, text in results.items():
            example_type = custom_id.rsplit("-", 1)[0]
            grounding = list(grounding_map.get(custom_id, ()))
            try:
                messages = parse_example(text)
            except ValueError as error:
                rejects.write(json.dumps({"custom_id": custom_id, "error": str(error)}) + "\n")
                rejected += 1
                continue
            narratives_for_id = narrative_map.get(custom_id, ())
            hard, flags = validate_example(
                example_type, messages, grounding, pages_by_id,
                narratives=narratives_for_id, personal_terms=terms, short_ok=short_ok,
            )
            if hard:
                rejects.write(json.dumps({"custom_id": custom_id, "hard": hard}) + "\n")
                rejected += 1
                continue
            candidates.append(
                make_candidate(
                    example_type, messages, grounding, flags,
                    situated=bool(narratives_for_id),
                )
            )

    generic_count = round(synth.total_examples * synth.generic_fraction)
    for messages in load_generic_examples(
        url=synth.generic_url, cache_path=synth.generic_cache_path,
        count=generic_count, seed=synth.seed, fetch_fn=FETCH_GENERIC,
    ):
        candidates.append(make_candidate("generic", messages, [], []))

    count = write_candidates(candidates, out_path)
    flagged = sum(1 for c in candidates if c.flags)
    auto = sum(1 for c in candidates if c.auto_accept)
    print(
        f"Candidates: {count} written ({auto} auto-accept, {flagged} flagged for "
        f"review); {rejected} rejected -> {rejects_path}"
    )
    print(f"Holdout: {len(bundle.holdout_ids)} pages reserved -> {holdout_path}")
    print(f"Review flagged candidates: personalised-agents curate (examples tab), then: export")
    return 0
