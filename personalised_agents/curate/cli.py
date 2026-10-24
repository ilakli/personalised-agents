"""The `curate` subcommand: build the web app on first run, then serve it.

Node/npm is a prerequisite for this stage only. The session token is
generated fresh every run and reaches the server via the child environment —
never via a file or a CLI argument (argv is world-readable on some systems).
"""

from __future__ import annotations

import argparse
import os
import queue
import re
import secrets
import shutil
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path

URL_PATTERN = re.compile(r"(http://127\.0\.0\.1:\d+/\?token=[\w~-]+)")
URL_TIMEOUT_SECONDS = 30.0


def generate_token() -> str:
    return secrets.token_urlsafe(32)


def parse_server_url(line: str) -> str | None:
    match = URL_PATTERN.search(line)
    return match.group(1) if match else None


def node_missing_message() -> str:
    return (
        "The curate stage needs node and npm (every other stage is pure Python).\n"
        "Install them from https://nodejs.org or via your package manager, then re-run."
    )


def needs_build(web_dir: Path) -> bool:
    built = web_dir / "dist" / "index.html"
    if not built.exists():
        return True
    built_at = built.stat().st_mtime
    sources = [web_dir / "index.html"]
    for tree in ("src", "server"):
        tree_path = web_dir / tree
        if tree_path.exists():
            sources.extend(tree_path.rglob("*"))
    return any(
        source.is_file() and source.stat().st_mtime > built_at for source in sources
    )


def add_parser(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser(
        "curate", help="Review domains and pages in the local curation app"
    )
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--web-dir", default="web")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--no-browser", action="store_true")
    parser.set_defaults(func=run)


def run(args: argparse.Namespace) -> int:
    web_dir = Path(args.web_dir)

    if shutil.which("node") is None or shutil.which("npm") is None:
        print(node_missing_message(), file=sys.stderr)
        return 1

    if not (web_dir / "node_modules").exists():
        print("First run: installing web dependencies (npm install)...")
        try:
            subprocess.run(["npm", "install"], cwd=web_dir, check=True)
        except subprocess.CalledProcessError:
            print("npm install failed; see output above and re-run once it's fixed.", file=sys.stderr)
            return 1
    if needs_build(web_dir):
        print("Building the curation app (npm run build)...")
        try:
            subprocess.run(["npm", "run", "build"], cwd=web_dir, check=True)
        except subprocess.CalledProcessError:
            print("npm run build failed; see output above and re-run once it's fixed.", file=sys.stderr)
            return 1

    token = generate_token()
    env = {
        **os.environ,
        "CURATE_TOKEN": token,
        # The server runs `status` (and, later, stages) with this venv's
        # Python, from the directory curate was started in.
        "PA_PYTHON": sys.executable,
        "PA_REPO_ROOT": str(Path.cwd()),
    }
    child = subprocess.Popen(
        [
            "npm", "run", "serve", "--",
            "--data-dir", str(Path(args.data_dir).resolve()),
            "--port", str(args.port),
        ],
        cwd=web_dir,
        env=env,
        stdout=subprocess.PIPE,
        text=True,
    )

    line_queue: queue.Queue[str | None] = queue.Queue()

    def read_lines() -> None:
        try:
            for line in child.stdout:  # type: ignore[union-attr]
                line_queue.put(line)
        finally:
            line_queue.put(None)

    reader = threading.Thread(target=read_lines, daemon=True)
    reader.start()

    url = None
    try:
        deadline = time.time() + URL_TIMEOUT_SECONDS
        while True:
            remaining = deadline - time.time()
            if remaining <= 0:
                print(
                    f"The curate server did not start within {URL_TIMEOUT_SECONDS}s.",
                    file=sys.stderr,
                )
                child.terminate()
                return 1
            try:
                line = line_queue.get(timeout=remaining)
                if line is None:
                    break
                url = parse_server_url(line)
                if url:
                    break
            except queue.Empty:
                print(
                    f"The curate server did not start within {URL_TIMEOUT_SECONDS}s.",
                    file=sys.stderr,
                )
                child.terminate()
                return 1

        if url is None:
            print("The curate server did not start (no URL printed).", file=sys.stderr)
            child.terminate()
            return 1

        print(f"curate is running at {url}  (Ctrl-C to stop)")
        if not args.no_browser:
            webbrowser.open(url)
        child.wait()
        return 0
    except KeyboardInterrupt:
        child.terminate()
        return 0
