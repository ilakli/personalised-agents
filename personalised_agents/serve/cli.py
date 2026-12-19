"""The `serve` subcommand: deploy your trained LoRA as a private, scale-to-zero
OpenAI-compatible endpoint on Modal and print client configs for Goose, Jan,
OpenClaw, and the local MCP memory server."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path
from typing import Callable

from personalised_agents.config import Config, load_config
from personalised_agents.evaluate.arms import current_adapter
from personalised_agents.evaluate.backends import MODAL_SETUP_HINT, modal_configured
from personalised_agents.serve.modal_backend import (
    delete_from_modal_volume,
    lookup_modal_endpoint_url,
    upload_to_modal_volume,
)
from personalised_agents.serve.config_gen import (
    DEFAULT_MODEL_NAME,
    DEFAULT_SERVE_STATE,
    DEFAULT_SERVE_TOKEN,
    DEFAULT_TOOL_CALL_PARSER,
    DEPLOY_APP_NAME,
    DEPLOY_SECRET,
    DEPLOY_VOLUME,
    build_deploy_manifest,
    ensure_serve_token,
    extract_modal_endpoint_url,
    load_serve_state,
    render_client_guides,
    save_serve_state,
)


def add_parser(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser(
        "serve",
        help="Deploy or manage a private scale-to-zero OpenAI-compatible API for your fine-tuned model on Modal",
    )
    parser.add_argument("--config", default="config.yaml")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--deploy", action="store_true", help="upload current adapter and deploy scale-to-zero Modal endpoint")
    mode.add_argument("--teardown", action="store_true", help="stop the Modal app and delete your adapter from Modal")
    mode.add_argument("--clients", action="store_true", help="print connection snippets for Goose, Jan, OpenClaw, and MCP")
    mode.add_argument("--status", action="store_true", help="show current deployment status")
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME, help="served LoRA model ID (default: personal)")
    parser.add_argument("--tool-call-parser", default=DEFAULT_TOOL_CALL_PARSER, help="vLLM tool-call parser (default: qwen3_xml)")
    parser.add_argument("--show-token", action="store_true", help="include the bearer API key in client snippets")
    parser.add_argument("--yes", action="store_true", help="skip the cost/privacy confirmation")
    parser.set_defaults(func=run)


def _confirm(question: str) -> bool:
    try:
        answer = input(question)
    except EOFError:
        return False
    return answer.strip().lower() in ("y", "yes")


def _run_modal_cmd(cmd: list[str], *, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    merged_env = dict(os.environ)
    if env:
        merged_env.update(env)
    return subprocess.run(cmd, capture_output=True, text=True, env=merged_env, check=False)


def make_uploader() -> Callable[[dict, Path], None]:
    return upload_to_modal_volume


def make_deleter() -> Callable[[], None]:
    return delete_from_modal_volume


def make_url_lookup() -> Callable[[str], str | None]:
    return lookup_modal_endpoint_url


def make_cmd_runner() -> Callable[..., subprocess.CompletedProcess[str]]:
    return _run_modal_cmd


def _deploy(args: argparse.Namespace, config: Config) -> int:
    if not modal_configured():
        print(MODAL_SETUP_HINT, file=sys.stderr)
        return 1
    adapter, reason = current_adapter(config.train.models_path)
    if adapter is None:
        print(f"Cannot deploy: {reason}", file=sys.stderr)
        return 1

    e = config.evaluate
    manifest = build_deploy_manifest(
        config,
        adapter,
        model_name=args.model_name,
        tool_call_parser=args.tool_call_parser,
    )
    print(f"Deploying {e.hf_repo} + adapter {adapter.run_id} as model `{args.model_name}` on Modal ({e.modal_gpu}).")
    print(
        f"Cost: $0/hr while idle (scales to zero after 5 min); ~${e.modal_gpu_per_hour:.2f}/hr "
        "only while actively chatting."
    )
    print(
        f"Sends to Modal: your LoRA adapter ({adapter.path}) to private Volume `{DEPLOY_VOLUME}`, "
        "and chat prompts you send from your client."
    )
    if not args.yes and not _confirm("Deploy? [y/N] "):
        print("Nothing deployed.")
        return 0

    token = ensure_serve_token(DEFAULT_SERVE_TOKEN)
    runner = make_cmd_runner()

    print(f"Uploading adapter and manifest to Modal Volume `{DEPLOY_VOLUME}` ...")
    make_uploader()(manifest, adapter.path)

    print(f"Syncing private bearer token to Modal Secret `{DEPLOY_SECRET}` ...")
    secret_res = runner(
        [sys.executable, "-m", "modal", "secret", "create", "--force", DEPLOY_SECRET, f"PA_SERVE_API_KEY={token}"]
    )
    if secret_res.returncode != 0:
        print(f"Failed to create Modal secret: {secret_res.stderr.strip() or secret_res.stdout.strip()}", file=sys.stderr)
        return 1

    modal_file = Path(__file__).with_name("modal_serve.py")
    print(f"Deploying Modal app `{DEPLOY_APP_NAME}` ...")
    deploy_res = runner(
        [sys.executable, "-m", "modal", "deploy", str(modal_file)],
        env={"PA_MODAL_GPU": e.modal_gpu, "COLUMNS": "240"},
    )
    combined = (deploy_res.stdout or "") + "\n" + (deploy_res.stderr or "")
    if deploy_res.returncode != 0:
        print(f"Modal deploy failed:\n{combined.strip()}", file=sys.stderr)
        return 1

    url = make_url_lookup()(DEPLOY_APP_NAME) or extract_modal_endpoint_url(combined)
    state = {
        **manifest,
        "app_name": DEPLOY_APP_NAME,
        "endpoint_url": url or "",
    }
    save_serve_state(DEFAULT_SERVE_STATE, state)

    if url:
        print("\nDeployed successfully!")
        print(render_client_guides(
            url,
            model_name=args.model_name,
            token_path=DEFAULT_SERVE_TOKEN,
            token_override=token if args.show_token else None,
        ))
    else:
        print("Deployed, but could not parse the endpoint URL from Modal output:")
        print(combined.strip())
    return 0


def _teardown(args: argparse.Namespace) -> int:
    if not modal_configured():
        print(MODAL_SETUP_HINT, file=sys.stderr)
        return 1
    if not args.yes and not _confirm(
        f"Stop `{DEPLOY_APP_NAME}` and delete your adapter from Modal Volume `{DEPLOY_VOLUME}`? [y/N] "
    ):
        print("Cancelled.")
        return 0
    runner = make_cmd_runner()
    res = runner([sys.executable, "-m", "modal", "app", "stop", DEPLOY_APP_NAME])
    if res.returncode != 0:
        print(f"Note: modal app stop returned {res.returncode}: {(res.stderr or res.stdout).strip()}")
    try:
        make_deleter()()
    except Exception as exc:  # noqa: BLE001
        print(f"Note: could not delete remote volume files ({exc}).")
    if DEFAULT_SERVE_STATE.exists():
        DEFAULT_SERVE_STATE.unlink()
    print(f"Torn down `{DEPLOY_APP_NAME}` and removed remote adapter files.")
    return 0


def _show_status(args: argparse.Namespace) -> int:
    state = load_serve_state(DEFAULT_SERVE_STATE)
    url = state.get("endpoint_url", "")
    if not url:
        print("No active deployment recorded in data/serve.json.")
        print("Run `personalised-agents serve --deploy` to deploy your fine-tuned LoRA on Modal.")
        return 0
    token = ensure_serve_token(DEFAULT_SERVE_TOKEN) if args.show_token else None
    print(f"App:        {state.get('app_name', DEPLOY_APP_NAME)}")
    print(f"Adapter:    {state.get('run_id', '?')} ({state.get('hf_repo', '?')} on {state.get('gpu', '?')})")
    print(f"Deployed:   {state.get('deployed_at', '?')}")
    print()
    print(render_client_guides(
        url,
        model_name=state.get("model_name", DEFAULT_MODEL_NAME),
        token_path=DEFAULT_SERVE_TOKEN,
        token_override=token,
    ))
    return 0


def run(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    if args.deploy:
        return _deploy(args, config)
    if args.teardown:
        return _teardown(args)
    return _show_status(args)
