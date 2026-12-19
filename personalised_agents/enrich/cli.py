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

from personalised_agents.capture.store import load_captures
from personalised_agents.claude_batch import AnthropicBatchClient
from personalised_agents.config import Config, MissingSecretError, load_config
from personalised_agents.curate.store import load_effective_decisions
from personalised_agents.enrich.browser_fetch import (
    BrowserUnavailableError,
    backfill_title_only_pages,
    browser_fetcher,
    open_login_browser,
)
from personalised_agents.enrich.clusters import cluster_pages, label_clusters, write_clusters
from personalised_agents.enrich.fetch import coverage, default_fetch, fetch_pages, load_pages
from personalised_agents.enrich.filtering import domain_of, filter_records, is_blocked_url
from personalised_agents.enrich.gate import read_candidates, resolve_gate, write_candidates
from personalised_agents.enrich.intent_run import generate_intent
from personalised_agents.enrich.profile import CorpusStats, render_profile, write_profile
from personalised_agents.enrich.scoring import DomainStat, UrlScore, domain_stats, score_urls
from personalised_agents.enrich.summarise import summarise_pages
from personalised_agents.enrich.trails import build_trails, write_trails
from personalised_agents.enrich.trends import compute_trends
from personalised_agents.extract.records import read_jsonl

FETCH_FN = default_fetch
BROWSER_FETCHER_CM = browser_fetcher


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
    phase.add_argument(
        "--browser-login",
        action="store_true",
        help="Open a dedicated Chromium window to sign into sites for --browser --use-profile backfill",
    )
    parser.add_argument("--history", default="data/history.jsonl")
    parser.add_argument("--decisions", default=None)
    parser.add_argument("--review-dir", default=None)
    parser.add_argument("--corpus-dir", default=None)
    parser.add_argument("--captures-dir", default=None)
    parser.add_argument(
        "--trails-only",
        action="append",
        default=[],
        metavar="DOMAIN",
        help="Keep DOMAIN in trails/trends without consuming top_pages fetch slots (repeatable)",
    )
    parser.add_argument(
        "--browser",
        action="store_true",
        help="Run optional local Playwright fallback on pages still title-only after HTTP fetch",
    )
    parser.add_argument(
        "--use-profile",
        action="store_true",
        help="With --browser, reuse the dedicated profile from --browser-login",
    )
    parser.add_argument("--browser-profile-dir", default=None)
    parser.set_defaults(func=run)


def _merge_capture_domain_stats(
    stats: list[DomainStat],
    *,
    captures_dir: Path,
    extra_keywords: tuple[str, ...],
) -> list[DomainStat]:
    """Ensure domains from local captures/connectors (such as `local.library`
    or agent-ingested domains) appear in candidate_domains.json so they pass
    through the same explicit curate review gate as browsed domains."""
    captures = load_captures(captures_dir)
    if not captures:
        return stats
    by_domain = {s.domain: [s.visit_count, s.url_count] for s in stats}
    seen_capture_domains: dict[str, int] = {}
    for cap in captures.values():
        if is_blocked_url(cap.url, extra_keywords):
            continue
        seen_capture_domains[cap.domain] = seen_capture_domains.get(cap.domain, 0) + 1
    for dom, count in seen_capture_domains.items():
        if dom not in by_domain:
            by_domain[dom] = [count, count]
    merged = [
        DomainStat(domain=dom, visit_count=visits, url_count=urls)
        for dom, (visits, urls) in by_domain.items()
    ]
    merged.sort(key=lambda s: (-s.visit_count, s.domain))
    return merged


def _merge_captured_scores(
    scores: list[UrlScore],
    *,
    captures_dir: Path,
    kept_domains: set[str],
    extra_keywords: tuple[str, ...],
) -> list[UrlScore]:
    """Include local captures/imports from explicitly kept, non-blocked domains
    even if they have not yet appeared in history.jsonl (e.g. mobile AI chats or
    pages captured since the last extract)."""
    captures = load_captures(captures_dir)
    if not captures:
        return scores
    seen = {s.url for s in scores}
    merged = list(scores)
    for cap in captures.values():
        if cap.url in seen or cap.domain not in kept_domains:
            continue
        if is_blocked_url(cap.url, extra_keywords):
            continue
        dwell = max(cap.dwell_seconds, 60)
        merged.append(
            UrlScore(
                url=cap.url,
                title=cap.title,
                domain=cap.domain,
                visit_count=1,
                total_dwell_seconds=dwell,
                score=dwell,
            )
        )
    merged.sort(key=lambda s: (-s.score, s.url))
    return merged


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
    captures_dir = Path(args.captures_dir or enrich.captures_dir)
    browser_profile_dir = Path(args.browser_profile_dir or enrich.browser_profile_dir)
    decisions_path = Path(args.decisions or enrich.decisions_path)
    history_path = Path(args.history)

    if args.browser_login:
        try:
            open_login_browser(browser_profile_dir)
        except BrowserUnavailableError as error:
            print(str(error), file=sys.stderr)
            return 1
        return 0

    if not history_path.exists():
        print(f"No history at {history_path}; run extract first.", file=sys.stderr)
        return 1

    records = read_jsonl(history_path)
    kept_records, dropped = filter_records(records, enrich.blocklist_extra)
    print(f"Privacy filter: kept {len(kept_records)} records, dropped {len(dropped)}.")

    candidates_path = review_dir / "candidate_domains.json"

    if args.filter_phase:
        stats = _merge_capture_domain_stats(
            domain_stats(kept_records),
            captures_dir=captures_dir,
            extra_keywords=enrich.blocklist_extra,
        )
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

    scores = _merge_captured_scores(
        score_urls(confirmed),
        captures_dir=captures_dir,
        kept_domains=kept_domains,
        extra_keywords=enrich.blocklist_extra,
    )
    trails_only = tuple(enrich.trails_only_domains) + tuple(args.trails_only or ())
    pages = fetch_pages(
        scores,
        FETCH_FN,
        max_pages=enrich.top_pages,
        delay_seconds=enrich.fetch_delay_seconds,
        pages_dir=corpus_dir / "pages",
        log_path=corpus_dir / "fetch_log.jsonl",
        captures_dir=captures_dir,
        trails_only_domains=trails_only,
    )
    if args.browser:
        profile_arg = browser_profile_dir if args.use_profile else None
        if profile_arg is not None and not profile_arg.exists():
            print(
                f"No browser profile at {profile_arg}; run `personalised-agents enrich --browser-login` first.",
                file=sys.stderr,
            )
            return 1
        try:
            with BROWSER_FETCHER_CM(profile_dir=profile_arg) as bfetch:
                pages, upgraded = backfill_title_only_pages(
                    pages,
                    bfetch,
                    pages_dir=corpus_dir / "pages",
                    delay_seconds=max(enrich.fetch_delay_seconds, 0.5),
                    signed_in=profile_arg is not None,
                )
            print(f"Browser fallback upgraded {upgraded:,} title-only page(s).")
        except BrowserUnavailableError as error:
            print(str(error), file=sys.stderr)
            return 1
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
