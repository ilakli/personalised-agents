"""`personalised-agents status`: where the pipeline stands and what to do
next. `--json` is what the curate app's pipeline tab reads."""

from __future__ import annotations

import argparse
import json
import sys

from personalised_agents.config import load_config
from personalised_agents.pipeline.status import build_status, render_text


def add_parser(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser("status", help="Show where the pipeline stands and what to do next")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--json", action="store_true", help="machine-readable output (the curate app reads it)")
    parser.set_defaults(func=run)


def run(args: argparse.Namespace) -> int:
    try:
        status = build_status(load_config(args.config))
    except Exception as error:  # one line the app can show, not a traceback
        print(f"status failed: {type(error).__name__}: {error}", file=sys.stderr)
        return 1
    print(json.dumps(status, ensure_ascii=False) if args.json else render_text(status))
    return 0
