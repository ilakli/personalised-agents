"""The `enrich` subcommand. Phases:

  enrich --filter     privacy filter -> data/review/candidate_domains.json, stop
  enrich --confirmed  read + summarise + cluster + profile for explicitly kept domains;
                      a re-run reads again only new and title-only pages
  enrich --recluster  re-cluster an existing corpus (no fetch, no summarise);
                      writes clusters.json for corpora built before it existed
  enrich --intent     grounded "why" narratives per cluster -> data/corpus/intent.jsonl

The privacy filter runs first in EVERY phase, and the gate has no bypass.
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

from personalised_agents.claude_batch import AnthropicBatchClient
from personalised_agents.config import Config, MissingSecretError, load_config
from personalised_agents.curate.store import load_effective_decisions
from personalised_agents.enrich.clusters import cluster_pages, label_clusters, write_clusters
from personalised_agents.enrich.fetch import coverage, default_fetch, fetch_pages, load_pages
from personalised_agents.enrich.filtering import domain_of, filter_records
from personalised_agents.enrich.gate import read_candidates, resolve_gate, write_candidates
from personalised_agents.enrich.intent_run import generate_intent
from personalised_agents.enrich.profile import CorpusStats, render_profile, write_profile
from personalised_agents.enrich.scoring import domain_stats, score_urls
from personalised_agents.enrich.summarise import summarise_pages
from personalised_agents.enrich.trails import build_trails, write_trails
from personalised_agents.enrich.trends import compute_trends
from personalised_agents.extract.records import read_jsonl

FETCH_FN = default_fetch


def make_batch_client(config: Config) -> AnthropicBatchClient:
    return AnthropicBatchClient(poll_seconds=config.enrich.batch_poll_seconds)


def add_parser(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser(
        "enrich", help="Privacy-filter history, review domains, build the corpus"
    )
    parser.add_argument("--config", default="config.yaml")
    phase = parser.add_mutually_exclusive_group(required=True)
    phase.add_argument("--filter", action="store_true", dest="filter_phase")
    phase.add_argument("--confirmed", action="store_true")
    phase.add_argument("--recluster", action="store_true")
    phase.add_argument("--intent", action="store_true")
    parser.add_argument("--history", default="data/history.jsonl")
    parser.add_argument("--decisions", default=None)
    parser.add_argument("--review-dir", default=None)
    parser.add_argument("--corpus-dir", default=None)
    parser.set_defaults(func=run)


def build_profile(pages, confirmed, client, enrich, corpus_dir: Path, now: datetime) -> int:
    """Cluster + label + trends + trails + profile.md + clusters.json.
    Shared by --confirmed and --recluster. Returns the trail count."""
    groups = cluster_pages(pages, n_clusters=enrich.clusters)
    clusters = label_clusters(groups, client, model=enrich.label_model)
    write_clusters(clusters, corpus_dir / "clusters.json")

    trends = compute_trends(
        confirmed, now=now,
        recent_days=enrich.recent_days, min_visits=enrich.min_trend_visits,
    )
    trail_count = write_trails(build_trails(confirmed), corpus_dir / "trails.jsonl")

    all_times = [t for r in confirmed for t in r.visit_times]
    stats = CorpusStats(
        page_count=len(pages),
        domain_count=len({p.domain for p in pages}),
        first_visit=min(all_times).date().isoformat() if all_times else "-",
        last_visit=max(all_times).date().isoformat() if all_times else "-",
    )
    write_profile(render_profile(clusters, trends, stats, now), corpus_dir / "profile.md")
    return trail_count


def run(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    enrich = config.enrich
    review_dir = Path(args.review_dir or enrich.review_dir)
    corpus_dir = Path(args.corpus_dir or enrich.corpus_dir)
    decisions_path = Path(args.decisions or enrich.decisions_path)
    history_path = Path(args.history)

    if not history_path.exists():
        print(f"No history at {history_path}; run extract first.", file=sys.stderr)
        return 1

    records = read_jsonl(history_path)
    kept_records, dropped = filter_records(records, enrich.blocklist_extra)
    print(f"Privacy filter: kept {len(kept_records)} records, dropped {len(dropped)}.")

    candidates_path = review_dir / "candidate_domains.json"

    if args.filter_phase:
        stats = domain_stats(kept_records)
        count = write_candidates(stats, candidates_path, datetime.now(timezone.utc))
        print(f"Wrote {count} candidate domains to {candidates_path}.")
        print("Review them: personalised-agents curate  — then re-run: enrich --confirmed")
        return 0

    if not candidates_path.exists():
        print(f"No candidates at {candidates_path}; run enrich --filter first.", file=sys.stderr)
        return 1

    gate = resolve_gate(
        read_candidates(candidates_path), load_effective_decisions(decisions_path)
    )
    if not gate.kept:
        print(
            "The review gate requires explicit keep decisions; none found. "
            "Review your domains: personalised-agents curate.",
            file=sys.stderr,
        )
        return 1
    print(
        f"Gate: {len(gate.kept)} kept, {len(gate.vetoed)} vetoed, "
        f"{len(gate.undecided)} undecided (skipped)."
    )

    try:
        client = make_batch_client(config)
    except MissingSecretError:
        print(
            "ANTHROPIC_API_KEY is not set; set it before running enrich --confirmed.",
            file=sys.stderr,
        )
        return 1

    kept_domains = set(gate.kept)
    confirmed = [r for r in kept_records if domain_of(r.url) in kept_domains]

    if args.intent:
        if not (corpus_dir / "clusters.json").exists():
            print(
                f"No clusters at {corpus_dir}/clusters.json; run enrich --confirmed "
                "(or enrich --recluster for an existing corpus) first.",
                file=sys.stderr,
            )
            return 1
        result = generate_intent(
            corpus_dir=corpus_dir, decisions_path=decisions_path, records=confirmed,
            client=client, enrich=enrich,
            holdout_fraction=config.synthesize.holdout_fraction,
            now=datetime.now(timezone.utc),
        )
        print(
            f"Intent: {result.cluster_total} cluster records "
            f"({result.cluster_new} new, {result.cluster_reused} unchanged, "
            f"{result.cluster_failed} failed validation -> {corpus_dir}/intent_rejects.jsonl)."
        )
        if result.global_status == "awaiting-review":
            print(
                f"Global record: awaiting review ({result.undecided} cluster records undecided). "
                "Review them: personalised-agents curate (intent tab), then re-run enrich --intent."
            )
        elif result.global_status == "no-narratives":
            print("Global record: skipped — no kept or edited cluster narratives.")
        elif result.global_status == "failed":
            print("Global record: reply failed validation; re-run enrich --intent to retry.")
        else:
            print(f"Global record: {result.global_status}. Review it: personalised-agents curate (intent tab).")
        return 0

    if args.recluster:
        pages_dir = corpus_dir / "pages"
        if not pages_dir.exists():
            print(f"No corpus at {corpus_dir}; run enrich --confirmed first.", file=sys.stderr)
            return 1
        pages = [p for p in load_pages(pages_dir) if p.domain in kept_domains]
        trail_count = build_profile(pages, confirmed, client, enrich, corpus_dir, datetime.now(timezone.utc))
        print(f"Re-clustered {len(pages)} pages: {corpus_dir}/clusters.json, profile.md, trails.jsonl ({trail_count})")
        return 0

    scores = score_urls(confirmed)
    pages = fetch_pages(
        scores,
        FETCH_FN,
        max_pages=enrich.top_pages,
        delay_seconds=enrich.fetch_delay_seconds,
        pages_dir=corpus_dir / "pages",
        log_path=corpus_dir / "fetch_log.jsonl",
    )
    print(f"Pages ready: {len(pages):,}. Summarising the ones without a summary.")

    pages = summarise_pages(
        pages,
        client,
        model=enrich.summary_model,
        text_limit=enrich.page_text_limit,
        pages_dir=corpus_dir / "pages",
    )
    print("Summaries done.")
    print(coverage(pages))

    trail_count = build_profile(pages, confirmed, client, enrich, corpus_dir, datetime.now(timezone.utc))
    print(f"Corpus ready: {corpus_dir}/pages, clusters.json, trails.jsonl ({trail_count}), profile.md")
    return 0
