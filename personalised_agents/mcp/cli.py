"""The `mcp` subcommand: run the local-only stdio MCP server for agents."""

from __future__ import annotations

import argparse

from personalised_agents.mcp.server import MCPHandler, serve_stdio


def add_parser(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser(
        "mcp", help="Run the local-only MCP server over stdio so AI agents can inspect status and ingest documents"
    )
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--captures-dir", default=None)
    parser.set_defaults(func=run)


def run(args: argparse.Namespace) -> int:
    handler = MCPHandler(config_path=args.config, captures_dir=args.captures_dir)
    return serve_stdio(handler)
