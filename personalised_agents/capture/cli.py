"""The `capture` subcommand: run the local browser-capture receiver, inspect
stored captures, import exported JSONL, or configure macOS login auto-start."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from personalised_agents.capture.launchd import install_launchd, uninstall_launchd
from personalised_agents.capture.server import make_server
from personalised_agents.capture.store import (
    ensure_token,
    import_jsonl,
    import_jsonl_lines,
    load_captures,
)
from personalised_agents.config import load_config
from personalised_agents.enrich.filtering import is_blocked_url
from personalised_agents.train.runs import TrainLock


def add_parser(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser(
        "capture", help="Local receiver and store for the Chrome capture extension"
    )
    parser.add_argument("--config", default="config.yaml")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--serve", action="store_true", help="Run local 127.0.0.1 capture receiver")
    mode.add_argument("--token", action="store_true", help="Print (or create) the capture token")
    mode.add_argument("--status", action="store_true", help="Show stored capture counts")
    mode.add_argument(
        "--import-jsonl",
        metavar="PATH",
        help="Import exported captures .jsonl file (or '-' to read from stdin)",
    )
    mode.add_argument(
        "--install-launchd", action="store_true", help="Write macOS LaunchAgent plist for auto-start"
    )
    mode.add_argument(
        "--uninstall-launchd", action="store_true", help="Remove macOS LaunchAgent plist"
    )
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--captures-dir", default=None)
    parser.add_argument("--token-path", default=None)
    parser.add_argument("--json", action="store_true", dest="as_json", help="Print machine-readable JSON")
    parser.set_defaults(func=run)


def run(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    cap_cfg = config.capture
    port = args.port if args.port is not None else cap_cfg.port
    captures_dir = Path(args.captures_dir or cap_cfg.captures_dir)
    token_path = Path(args.token_path or cap_cfg.token_path)
    extra_keywords = config.enrich.blocklist_extra

    def blocked(url: str) -> bool:
        return is_blocked_url(url, extra_keywords)

    if args.token:
        token = ensure_token(token_path)
        print(f"Server URL: http://127.0.0.1:{port}")
        print(f"Token:      {token}")
        return 0

    if args.status:
        captures = load_captures(captures_dir)
        sources = Counter(c.source for c in captures.values())
        domains = Counter(c.domain for c in captures.values())
        if args.as_json:
            print(
                json.dumps(
                    {
                        "captures_dir": str(captures_dir),
                        "total": len(captures),
                        "sources": dict(sources.most_common()),
                        "top_domains": dict(domains.most_common(20)),
                    },
                    indent=2,
                )
            )
            return 0
        print(f"{len(captures):,} captured pages in {captures_dir}")
        if captures:
            print("Sources: " + " · ".join(f"{k} {v:,}" for k, v in sources.most_common()))
            print("Top domains: " + " · ".join(f"{k} {v:,}" for k, v in domains.most_common(10)))
        return 0

    if args.import_jsonl:
        if args.import_jsonl == "-":
            summary = import_jsonl_lines(sys.stdin, captures_dir, is_blocked=blocked)
            label = "stdin"
        else:
            src = Path(args.import_jsonl)
            if not src.exists():
                print(f"No capture export at {src}", file=sys.stderr)
                return 1
            summary = import_jsonl(src, captures_dir, is_blocked=blocked)
            label = str(src)
        if args.as_json:
            print(json.dumps({"source": label, **asdict(summary)}, indent=2))
        else:
            print(
                f"Imported {label}: stored {summary.stored:,}, "
                f"blocked {summary.blocked:,}, skipped {summary.skipped:,}."
            )
        return 0

    if args.install_launchd:
        ensure_token(token_path)
        target = install_launchd(
            python_executable=sys.executable,
            repo_root=Path.cwd(),
            port=port,
            log_dir=captures_dir / "logs",
        )
        print(f"Wrote LaunchAgent plist: {target}")
        print(f"Load it now with:\n  launchctl load -w '{target}'")
        return 0

    if args.uninstall_launchd:
        removed = uninstall_launchd()
        print("Removed LaunchAgent plist." if removed else "No LaunchAgent plist installed.")
        return 0

    if args.serve:
        token = ensure_token(token_path)
        captures_dir.mkdir(parents=True, exist_ok=True)
        with TrainLock(captures_dir / ".lock", process="capture"):
            server = make_server(
                host="127.0.0.1",
                port=port,
                captures_dir=captures_dir,
                token=token,
                is_blocked=blocked,
            )
            actual_port = server.server_address[1]
            print(f"Capture receiver listening on http://127.0.0.1:{actual_port}", flush=True)
            print(f"Token file: {token_path} (run `personalised-agents capture --token` to print)", flush=True)
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
            finally:
                server.server_close()
        return 0

    return 2
