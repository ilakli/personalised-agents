"""The `extract` subcommand: local browser databases → data/history.jsonl."""

from __future__ import annotations

import argparse
import json
import sqlite3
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


def profile_label(profile: BrowserProfile) -> str:
    """The Visit.browser value for a profile: plain browser name for the
    default profile, otherwise browser name plus profile marker so that
    visits from different profile directories never share a session
    (see assign_sessions, which sessionises per browser label)."""
    if profile.profile == "Default":
        return profile.browser
    marker = profile.profile.lower().replace(" ", "-")
    return f"{profile.browser}[{marker}]"


def collect_visits(
    profiles: Sequence[BrowserProfile], takeout_path: str | None
) -> tuple[list[Visit], bool, bool]:
    """Read every profile, skipping ones that can't be read.

    Returns the collected visits, whether at least one profile was read
    successfully (independent of whether it contained any visits, so the
    caller can tell "profiles existed but every one failed" apart from a
    clean run over empty-but-valid databases), and whether the takeout read
    succeeded (True if no takeout path was given).

    Takeout visits that duplicate a visit already read from a local browser
    (same URL, same visited_at truncated to the second -- Takeout's exported
    microsecond precision can drift from the local browser's) are dropped so
    the overlap between Takeout's export and a browser's local retention
    window isn't double-counted.
    """
    visits: list[Visit] = []
    any_profile_succeeded = False
    for profile in profiles:
        reader = READERS[profile.family]
        try:
            visits.extend(reader(profile.path, profile_label(profile)))
        except PermissionError:
            print(
                f"warning: permission denied reading {profile.path}; skipped. "
                "On macOS, grant your terminal Full Disk Access "
                "(System Settings → Privacy & Security → Full Disk Access).",
                file=sys.stderr,
            )
            continue
        except (sqlite3.OperationalError, sqlite3.DatabaseError) as exc:
            print(
                f"warning: database at {profile.path} could not be read "
                f"({exc}) and was skipped.",
                file=sys.stderr,
            )
            continue
        any_profile_succeeded = True

    takeout_succeeded = True
    if takeout_path:
        try:
            takeout_visits = read_takeout_history(takeout_path)
        except (FileNotFoundError, json.JSONDecodeError, ValueError) as exc:
            print(
                f"warning: takeout file at {takeout_path} could not be read "
                f"({exc}) and was skipped.",
                file=sys.stderr,
            )
            takeout_succeeded = False
        else:
            local_keys = {
                (v.url, v.visited_at.replace(microsecond=0)) for v in visits
            }
            visits.extend(
                v
                for v in takeout_visits
                if (v.url, v.visited_at.replace(microsecond=0)) not in local_keys
            )

    return visits, any_profile_succeeded, takeout_succeeded


def run(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    home = Path(args.home) if args.home else Path.home()
    wanted = tuple(args.browsers) if args.browsers else config.extract.browsers

    if sys.platform not in ("darwin", "linux") and not args.takeout:
        print(
            "extraction supports macOS and Linux; on other platforms use "
            "--takeout to merge a Google Takeout export instead.",
            file=sys.stderr,
        )
        return 1

    profiles = discover_browsers(home, sys.platform, wanted=wanted)
    if not profiles and not args.takeout:
        if wanted == ("auto",):
            print(f"No browser history found under {home}.", file=sys.stderr)
        else:
            print(
                f"No browser history found under {home} for: {', '.join(wanted)}",
                file=sys.stderr,
            )
        return 1

    visits, any_profile_succeeded, takeout_succeeded = collect_visits(
        profiles, args.takeout
    )
    succeeded = any_profile_succeeded or (bool(args.takeout) and takeout_succeeded)
    if (profiles or args.takeout) and not succeeded:
        # Every discovered profile failed to read (permission errors,
        # corrupt databases, ...) and takeout was either not given or also
        # failed: nothing was extracted. The warnings above explain why.
        return 1

    records = aggregate(visits, config.extract)
    output = Path(args.output or config.extract.output_path)
    count = write_jsonl(records, output)

    print(format_summary(summarise(records)))
    print(f"\nWrote {count} records to {output}")
    return 0
