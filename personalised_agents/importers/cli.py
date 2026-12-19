"""The `import` subcommand: built-in connectors for local folders, official
exports (ChatGPT, Claude, Goodreads), and the GitHub API — all writing
normalized CapturedPage records into data/captures/."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

from personalised_agents.config import load_config
from personalised_agents.curate.store import load_effective_decisions
from personalised_agents.enrich.filtering import domain_of, filter_records
from personalised_agents.enrich.gate import read_candidates, resolve_gate
from personalised_agents.extract.records import read_jsonl
from personalised_agents.importers.ai_chats import import_ai_chats
from personalised_agents.importers.folder import import_folder
from personalised_agents.importers.github import (
    GitHubAuthError,
    import_github_targets,
    make_github_api_client,
    parse_github_url,
    parse_repo_slug,
)
from personalised_agents.importers.goodreads import import_goodreads_csv
from personalised_agents.importers.registry import CONNECTORS

MAKE_GITHUB_CLIENT = make_github_api_client


def add_parser(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser(
        "import",
        help="Import from local folders, ChatGPT/Claude/Goodreads exports, or GitHub API into data/captures/",
    )
    parser.add_argument("--config", default="config.yaml")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--list", action="store_true", dest="list_connectors", help="List available connectors")
    src.add_argument("--folder", metavar="PATH", help="Import local folder/file (.md, .txt, .docx, .html, .pdf)")
    src.add_argument("--chatgpt", metavar="PATH", help="ChatGPT export .zip or conversations.json")
    src.add_argument("--claude", metavar="PATH", help="Claude export .zip or conversations.json")
    src.add_argument("--goodreads", metavar="PATH", help="Goodreads library CSV export")
    src.add_argument(
        "--github",
        action="store_true",
        help="Backfill github.com repos/issues/PRs from kept history (or --repo) via official GitHub API",
    )
    parser.add_argument("--captures-dir", default=None)
    parser.add_argument("--label", default=None, help="With --folder, collection label (defaults to folder name)")
    parser.add_argument("--kind", default="article", choices=("article", "book", "discussion", "software", "page"))
    parser.add_argument("--domain", default="local.library", help="With --folder, virtual domain for review gate")
    parser.add_argument("--min-turns", type=int, default=1, help="With --chatgpt/--claude, minimum user turns")
    parser.add_argument("--since", default=None, help="With --chatgpt/--claude, cutoff YYYY-MM-DD")
    parser.add_argument(
        "--shelf",
        action="append",
        default=[],
        help="With --goodreads, limit to shelf (repeatable, e.g. --shelf read)",
    )
    parser.add_argument(
        "--repo",
        action="append",
        default=[],
        help="With --github, explicit owner/repo to import (repeatable; otherwise reads kept history)",
    )
    parser.add_argument("--history", default="data/history.jsonl")
    parser.add_argument("--decisions", default=None)
    parser.add_argument("--review-dir", default=None)
    parser.add_argument("--dry-run", action="store_true", help="Preview counts without writing captures")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Print machine-readable JSON")
    parser.set_defaults(func=run)


def _parse_since(value: str | None) -> datetime | None:
    if not value:
        return None
    dt = datetime.fromisoformat(value)
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def _github_targets_from_history(args: argparse.Namespace, config) -> list:
    history_path = Path(args.history)
    if not history_path.exists():
        raise FileNotFoundError(f"No history at {history_path}; pass --repo owner/name or run extract first.")
    records = read_jsonl(history_path)
    kept_records, _ = filter_records(records, config.enrich.blocklist_extra)

    review_dir = Path(args.review_dir or config.enrich.review_dir)
    decisions_path = Path(args.decisions or config.enrich.decisions_path)
    candidates_path = review_dir / "candidate_domains.json"
    if candidates_path.exists():
        gate = resolve_gate(read_candidates(candidates_path), load_effective_decisions(decisions_path))
        if gate.kept and "github.com" not in set(gate.kept) and "www.github.com" not in set(gate.kept):
            raise RuntimeError("github.com is not kept in curate; approve github.com or pass --repo explicitly.")

    targets = []
    for rec in kept_records:
        if domain_of(rec.url) in ("github.com", "www.github.com"):
            target = parse_github_url(rec.url)
            if target is not None:
                targets.append(target)
    return list(dict.fromkeys(targets))


def run(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    captures_dir = Path(args.captures_dir or config.capture.captures_dir)

    if args.list_connectors:
        if args.as_json:
            print(json.dumps({"connectors": list(CONNECTORS)}, indent=2))
        else:
            for c in CONNECTORS:
                print(f"{c['id']:14s}  {c['name']} — {c['description']}")
                print(f"{'':14s}  cmd: {c['command']}")
        return 0

    if args.folder:
        try:
            result = import_folder(
                args.folder,
                captures_dir,
                label=args.label,
                kind=args.kind,
                domain=args.domain,
                dry_run=args.dry_run,
            )
        except FileNotFoundError as error:
            print(str(error), file=sys.stderr)
            return 1
        if args.as_json:
            print(json.dumps({"connector": "folder", "dry_run": args.dry_run, **asdict(result)}, indent=2))
        else:
            prefix = "[dry-run] " if args.dry_run else ""
            print(
                f"{prefix}Imported {result.imported:,} of {result.scanned:,} files from {result.folder} "
                f"(unsupported: {result.skipped_unsupported:,}, empty/large: {result.skipped_empty:,})."
            )
            if result.skipped_pdf_no_pypdf:
                print(
                    f"Skipped {result.skipped_pdf_no_pypdf:,} PDF file(s) because `pypdf` is not installed "
                    "(install optionally with `uv pip install pypdf`)."
                )
        return 0

    if args.goodreads:
        path = Path(args.goodreads)
        if not path.exists():
            print(f"Export file not found: {path}", file=sys.stderr)
            return 1
        result = import_goodreads_csv(
            path, captures_dir, shelves=tuple(args.shelf), dry_run=args.dry_run
        )
        if args.as_json:
            print(json.dumps({"connector": "goodreads", "dry_run": args.dry_run, **asdict(result)}, indent=2))
        else:
            prefix = "[dry-run] " if args.dry_run else ""
            shelves_str = ", ".join(f"{k}: {v}" for k, v in sorted(result.by_shelf.items()))
            print(
                f"{prefix}Imported {result.imported:,} of {result.total:,} Goodreads books "
                f"({shelves_str or 'none'}; skipped: {result.skipped:,})."
            )
        return 0

    if args.github:
        try:
            targets = (
                [parse_repo_slug(slug) for slug in args.repo]
                if args.repo
                else _github_targets_from_history(args, config)
            )
        except (FileNotFoundError, RuntimeError, ValueError) as error:
            print(str(error), file=sys.stderr)
            return 1
        try:
            api_get = MAKE_GITHUB_CLIENT() if not args.dry_run else (lambda _ep: None)
        except GitHubAuthError as error:
            print(str(error), file=sys.stderr)
            return 1
        result = import_github_targets(targets, captures_dir, api_get=api_get, dry_run=args.dry_run)
        if args.as_json:
            print(json.dumps({"connector": "github", "dry_run": args.dry_run, **asdict(result)}, indent=2))
        else:
            prefix = "[dry-run] " if args.dry_run else ""
            print(
                f"{prefix}GitHub: found {result.targets_found:,} target(s), "
                f"imported {result.imported:,}, failed {result.failed:,}."
            )
        return 0

    source = "chatgpt" if args.chatgpt else "claude"
    path = Path(args.chatgpt or args.claude)

    if not path.exists():
        print(f"Export file not found: {path}", file=sys.stderr)
        return 1

    try:
        since = _parse_since(args.since)
    except ValueError:
        print(f"Invalid --since date (expected YYYY-MM-DD): {args.since}", file=sys.stderr)
        return 1

    try:
        result = import_ai_chats(
            source,
            path,
            captures_dir,
            min_user_turns=max(1, args.min_turns),
            since=since,
            dry_run=args.dry_run,
        )
    except ValueError as error:
        print(f"Import failed: {error}", file=sys.stderr)
        return 1

    if args.as_json:
        print(json.dumps({"connector": source, "dry_run": args.dry_run, **asdict(result)}, indent=2))
    else:
        prefix = "[dry-run] " if args.dry_run else ""
        print(
            f"{prefix}Imported {result.imported:,} of {result.total:,} {result.source} conversations "
            f"(skipped empty: {result.skipped_empty:,}, before --since: {result.skipped_before_since:,})."
        )
        if not args.dry_run and result.imported:
            domain = "chatgpt.com" if source == "chatgpt" else "claude.ai"
            print(
                f"Saved to {captures_dir}. Ensure `{domain}` is kept in `curate`, "
                "then run `personalised-agents enrich --confirmed`."
            )
    return 0
