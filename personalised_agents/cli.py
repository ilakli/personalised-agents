"""Top-level command dispatcher for the personalised-agents pipeline."""

from __future__ import annotations

import argparse
import sys

from personalised_agents import __version__
from personalised_agents.capture import cli as capture_cli
from personalised_agents.config import load_env_file
from personalised_agents.curate import cli as curate_cli
from personalised_agents.enrich import cli as enrich_cli
from personalised_agents.evaluate import cli as evaluate_cli
from personalised_agents.export import cli as export_cli
from personalised_agents.extract import cli as extract_cli
from personalised_agents.importers import cli as importers_cli
from personalised_agents.mcp import cli as mcp_cli
from personalised_agents.pipeline import cli as pipeline_cli
from personalised_agents.serve import cli as serve_cli
from personalised_agents.synthesize import cli as synthesize_cli
from personalised_agents.taste import cli as taste_cli
from personalised_agents.train import cli as train_cli


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="personalised-agents",
        description="Turn your browsing history into a personalized model.",
    )
    parser.add_argument("--version", action="version", version=__version__)
    subparsers = parser.add_subparsers(dest="command", metavar="COMMAND")
    extract_cli.add_parser(subparsers)
    capture_cli.add_parser(subparsers)
    importers_cli.add_parser(subparsers)
    enrich_cli.add_parser(subparsers)
    curate_cli.add_parser(subparsers)
    synthesize_cli.add_parser(subparsers)
    export_cli.add_parser(subparsers)
    train_cli.add_parser(subparsers)
    evaluate_cli.add_parser(subparsers)
    taste_cli.add_parser(subparsers)
    pipeline_cli.add_parser(subparsers)
    mcp_cli.add_parser(subparsers)
    serve_cli.add_parser(subparsers)
    return parser


def main(argv: list[str] | None = None) -> int:
    load_env_file(".env")  # keys from the git-ignored .env; the shell's own values win
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_usage(file=sys.stderr)
        return 2
    return args.func(args)


if __name__ == "__main__":  # the curate app runs `python -m personalised_agents.cli`
    sys.exit(main())
