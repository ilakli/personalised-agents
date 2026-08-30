"""Top-level command dispatcher for the personalised-agents pipeline."""

from __future__ import annotations

import argparse
import sys

from personalised_agents import __version__


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="personalised-agents",
        description="Turn your browsing history into a personalized model.",
    )
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_subparsers(dest="command", metavar="COMMAND")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_usage(file=sys.stderr)
        return 2
    raise AssertionError(f"unhandled command: {args.command}")
