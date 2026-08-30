"""The `extract` subcommand: local browser databases → data/history.jsonl."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

from personalised_agents.config import load_config
from personalised_agents.extract.chromium import read_chromium_history
from personalised_agents.extract.discovery import BrowserProfile, discover_browsers
from personalised_agents.extract.firefox import read_firefox_history
from personalised_agents.extract.pipeline import aggregate, format_summary, summarise
from personalised_agents.extract.records import Visit, write_jsonl
from personalised_agents.extract.safari import read_safari_history
from personalised_agents.extract.takeout import read_takeout_history

READERS = {
    "chromium": read_chromium_history,
    "firefox": read_firefox_history,
    "safari": read_safari_history,
}


def add_parser(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser(
        "extract", help="Read local browser history into data/history.jsonl"
    )
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--output", default=None)
    parser.add_argument(
        "--browser",
        action="append",
        dest="browsers",
        default=None,
        help="Limit to this browser. Repeatable.",
    )
    parser.add_argument("--takeout", default=None, help="Path to BrowserHistory.json")
    parser.add_argument("--home", default=None, help="Override the home directory")
    parser.set_defaults(func=run)


def collect_visits(
    profiles: Sequence[BrowserProfile], takeout_path: str | None
) -> list[Visit]:
    visits: list[Visit] = []
    for profile in profiles:
        reader = READERS[profile.family]
        visits.extend(reader(profile.path, profile.browser))
    if takeout_path:
        visits.extend(read_takeout_history(takeout_path))
    return visits


def run(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    home = Path(args.home) if args.home else Path.home()
    wanted = tuple(args.browsers) if args.browsers else config.extract.browsers

    profiles = discover_browsers(home, sys.platform, wanted=wanted)
    if not profiles and not args.takeout:
        print(
            f"No browser history found under {home} for: {', '.join(wanted)}",
            file=sys.stderr,
        )
        return 1

    visits = collect_visits(profiles, args.takeout)
    records = aggregate(visits, config.extract)
    output = Path(args.output or config.extract.output_path)
    count = write_jsonl(records, output)

    print(format_summary(summarise(records)))
    print(f"\nWrote {count} records to {output}")
    return 0
