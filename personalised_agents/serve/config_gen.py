"""Pure helpers for deploying and connecting clients to your fine-tuned LoRA
served on Modal (no modal or network imports; 100% unit-testable locally)."""

from __future__ import annotations

import json
import os
import re
import secrets
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from personalised_agents.config import Config
from personalised_agents.evaluate.arms import AdapterInfo
from personalised_agents.evaluate.store import load_state, save_state
from personalised_agents.evaluate.vllm_side import lora_rank_slot

DEPLOY_APP_NAME = "personalised-agents-serve"
DEPLOY_VOLUME = "personalised-agents-deployed"
DEPLOY_SECRET = "personalised-agents-serve-key"
DEFAULT_MODEL_NAME = "personal"
DEFAULT_TOOL_CALL_PARSER = "qwen3_xml"
DEFAULT_SERVE_STATE = Path("data/serve.json")
DEFAULT_SERVE_TOKEN = Path("data/serve_token")

_MODAL_URL_RE = re.compile(r"https://[a-zA-Z0-9._-]+--personalised-agents-serve[^\s\"')]+")


def ensure_serve_token(token_path: str | Path = DEFAULT_SERVE_TOKEN) -> str:
    """Read or generate a per-user bearer token stored locally with 0600 perms."""
    path = Path(token_path)
    if path.is_file():
        existing = path.read_text(encoding="utf-8").strip()
        if existing:
            return existing
    path.parent.mkdir(parents=True, exist_ok=True)
    token = f"pa_live_{secrets.token_urlsafe(24)}"
    path.write_text(token + "\n", encoding="utf-8")
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass
    return token


def build_deploy_manifest(
    config: Config,
    adapter: AdapterInfo,
    *,
    model_name: str = DEFAULT_MODEL_NAME,
    tool_call_parser: str = DEFAULT_TOOL_CALL_PARSER,
) -> dict[str, Any]:
    e = config.evaluate
    return {
        "hf_repo": e.hf_repo,
        "hf_revision": e.hf_revision,
        "max_lora_rank": lora_rank_slot(config.train.lora_r),
        "model_name": model_name,
        "tool_call_parser": tool_call_parser,
        "gpu": e.modal_gpu,
        "run_id": adapter.run_id,
        "adapter_sha256": adapter.sha256,
        "deployed_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


def extract_modal_endpoint_url(output: str) -> str | None:
    """Parse the live web endpoint URL printed by `modal deploy`."""
    match = _MODAL_URL_RE.search(output)
    if match:
        return match.group(0).rstrip("/")
    for line in output.splitlines():
        if "https://" in line and ".modal.run" in line:
            m = re.search(r"https://[^\s\"')]+?\.modal\.run", line)
            if m:
                return m.group(0).rstrip("/")
    return None


def load_serve_state(path: str | Path = DEFAULT_SERVE_STATE) -> dict[str, Any]:
    return load_state(Path(path))


def save_serve_state(path: str | Path, state: dict[str, Any]) -> None:
    save_state(Path(path), state)


def render_client_guides(
    endpoint_url: str,
    *,
    model_name: str = DEFAULT_MODEL_NAME,
    token_path: str | Path = DEFAULT_SERVE_TOKEN,
    repo_root: str | Path | None = None,
    token_override: str | None = None,
) -> str:
    """Render copy-paste setup snippets for Goose, Jan, OpenClaw, and MCP."""
    base_v1 = endpoint_url.rstrip("/") + "/v1"
    api_key_placeholder = token_override or f"<contents of {token_path}>"
    root = str(Path(repo_root).resolve()) if repo_root else str(Path.cwd().resolve())

    openclaw_snippet = json.dumps(
        {
            "models": {
                "providers": {
                    "personal-modal": {
                        "baseUrl": base_v1,
                        "api": "openai-completions",
                        "apiKey": api_key_placeholder,
                        "models": [
                            {
                                "id": model_name,
                                "name": f"Personal LoRA ({model_name})",
                                "input": ["text"],
                                "max_model_len": 16384,
                            }
                        ],
                    }
                }
            }
        },
        indent=2,
    )

    mcp_snippet = json.dumps(
        {
            "mcpServers": {
                "personalised-agents": {
                    "command": "uv",
                    "args": ["--directory", root, "run", "personalised-agents", "mcp"],
                }
            }
        },
        indent=2,
    )

    lines = [
        f"Endpoint (OpenAI-compatible): {base_v1}",
        f"Model ID: {model_name}",
        f"API key file: {token_path}  (pass --show-token to print)",
        "",
        "--- Goose Desktop / CLI (Apache-2.0, Linux Foundation AAIF) ---",
        "Desktop: Settings -> Models -> Add Custom Provider (OpenAI-compatible):",
        f"  API Host: {base_v1}",
        f"  API Key:  {api_key_placeholder}",
        f"  Model:    {model_name}",
        "Desktop MCP: Extensions -> + Add custom extension (Stdio):",
        f"  Command:  uv --directory {root} run personalised-agents mcp",
        "CLI:",
        "  export GOOSE_PROVIDER=openai",
        f"  export OPENAI_HOST={base_v1}",
        f"  export OPENAI_API_KEY=$(cat {token_path})",
        f"  export GOOSE_MODEL={model_name}",
        "  goose session",
        "",
        "--- Jan (Apache-2.0, local-first desktop app) ---",
        "Settings -> Model Providers -> + Add OpenAI-Compatible Provider:",
        f"  Base URL: {base_v1}",
        f"  API Key:  {api_key_placeholder}",
        f"  Model ID: {model_name}",
        "",
        "--- OpenClaw (MIT, WhatsApp / Telegram / iMessage agent) ---",
        openclaw_snippet,
        "",
        "--- Local Memory MCP Server (gives your agent pa_search_memory + pa_read_memory) ---",
        mcp_snippet,
        "",
        "--- Quick curl sanity check ---",
        f'  curl -sS {base_v1}/chat/completions \\',
        f'    -H "Authorization: Bearer $(cat {token_path})" \\',
        '    -H "Content-Type: application/json" \\',
        f'    -d \'{{"model": "{model_name}", "messages": [{{"role": "user", "content": "Say hello in five words."}}]}}\'',
    ]
    return "\n".join(lines)
