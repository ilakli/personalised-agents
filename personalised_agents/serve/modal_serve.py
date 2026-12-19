"""Modal scale-to-zero OpenAI-compatible vLLM server for your fine-tuned LoRA.

Deployed via `personalised-agents serve --deploy` (or `modal deploy`).
Never imported by unit tests (tests compile it, matching evaluate/modal_app.py)."""

import json
import os
import shutil
import subprocess
from pathlib import Path

import modal

from personalised_agents.evaluate.vllm_side import (
    HF_CACHE_VOLUME,
    MAX_MODEL_LEN,
    VLLM_VERSION,
    needs_remap,
    remap_lora_key,
)
from personalised_agents.serve.config_gen import (
    DEFAULT_MODEL_NAME,
    DEFAULT_TOOL_CALL_PARSER,
    DEPLOY_APP_NAME,
    DEPLOY_SECRET,
    DEPLOY_VOLUME,
)

HF_CACHE = "/root/.cache/huggingface"
DEPLOYED = "/deployed"
PORT = 8000

hf_cache = modal.Volume.from_name(HF_CACHE_VOLUME, create_if_missing=True)
deployed = modal.Volume.from_name(DEPLOY_VOLUME, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(f"vllm=={VLLM_VERSION}")
    .env({"HF_XET_HIGH_PERFORMANCE": "1", "VLLM_USE_FLASHINFER_SAMPLER": "0"})
    .add_local_python_source("personalised_agents")
)

app = modal.App(DEPLOY_APP_NAME, image=image)


def _prepare_remapped_adapter(src: Path, dst: Path) -> Path:
    from safetensors.torch import load_file, save_file

    shutil.rmtree(dst, ignore_errors=True)
    shutil.copytree(src, dst)
    weights = dst / "adapter_model.safetensors"
    tensors = load_file(str(weights))
    if needs_remap(tensors):
        save_file({remap_lora_key(k): v for k, v in tensors.items()}, str(weights))
    return dst


@app.function(
    gpu=os.environ.get("PA_MODAL_GPU", "A100-80GB"),
    volumes={HF_CACHE: hf_cache, DEPLOYED: deployed},
    secrets=[modal.Secret.from_name(DEPLOY_SECRET)],
    min_containers=0,
    max_containers=1,
    scaledown_window=300,
    timeout=60 * 60,
)
@modal.concurrent(max_inputs=16)
@modal.web_server(port=PORT, startup_timeout=600)
def openai_server() -> None:
    deployed.reload()
    manifest_path = Path(DEPLOYED) / "manifest.json"
    if not manifest_path.is_file():
        raise RuntimeError(
            "No deployed adapter manifest found on Modal Volume. "
            "Run `personalised-agents serve --deploy` first."
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    adapter_dst = _prepare_remapped_adapter(
        Path(DEPLOYED) / "adapter",
        Path("/tmp/deployed-adapter"),
    )

    api_key = os.environ.get("PA_SERVE_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(f"Modal secret {DEPLOY_SECRET!r} is missing PA_SERVE_API_KEY.")

    model_name = manifest.get("model_name", DEFAULT_MODEL_NAME)
    tool_parser = manifest.get("tool_call_parser", DEFAULT_TOOL_CALL_PARSER)

    cmd = [
        "vllm",
        "serve",
        manifest["hf_repo"],
        "--revision",
        manifest["hf_revision"],
        "--language-model-only",
        "--enforce-eager",
        "--max-model-len",
        str(MAX_MODEL_LEN),
        "--enable-lora",
        "--max-lora-rank",
        str(manifest.get("max_lora_rank", 16)),
        "--lora-modules",
        f"{model_name}={adapter_dst}",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        tool_parser,
        "--default-chat-template-kwargs",
        json.dumps({"enable_thinking": False}),
        "--host",
        "0.0.0.0",
        "--port",
        str(PORT),
        "--api-key",
        api_key,
    ]
    subprocess.Popen(cmd)
