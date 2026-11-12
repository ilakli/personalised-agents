"""The four contestants. An arm is a backend plus what it is given besides
the question; its fingerprint hashes every input that can change its
answers, so changing one input re-runs only the arms it touches."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

from personalised_agents.config import EvaluateConfig
from personalised_agents.curate.store import item_id
from personalised_agents.evaluate.vllm_side import VLLM_VERSION
from personalised_agents.train.runs import RegistryError, load_registry

ARMS = ("base", "finetuned", "cheatsheet", "gpt")
VLLM = "modal-vllm"
OPENAI = "openai"

CHEATSHEET_FRAMING = """Background about the user:

{background}

{style}Use this background only where it genuinely changes the answer. Never invent personal details, history or preferences beyond what it says; if the question depends on something it does not cover, say you don't know. Do not mention that it was provided."""

THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL)


@dataclass(frozen=True)
class AdapterInfo:
    run_id: str
    path: Path
    sha256: str


@dataclass(frozen=True)
class Arm:
    name: str
    backend: str
    system: str | None
    adapter: AdapterInfo | None
    fingerprint: str


def background_text(
    profile: str,
    cluster_narratives: dict[int, str],
    cluster_labels: dict[int, str],
    global_narrative: str | None,
) -> str:
    """The same profile and reviewed narratives synthesis used, as one text:
    the cheat-sheet arm's background and the judge's ground truth."""
    parts = [profile.strip()] if profile.strip() else []
    for cid in sorted(cluster_narratives):
        parts.append(f"{cluster_labels.get(cid, f'Interest {cid}')}: {cluster_narratives[cid]}")
    if global_narrative:
        parts.append(f"Overall: {global_narrative}")
    return "\n\n".join(parts)


def cheatsheet_text(
    profile: str,
    cluster_narratives: dict[int, str],
    cluster_labels: dict[int, str],
    global_narrative: str | None,
    style: str | None = None,
) -> str:
    """The background as one system prompt: the control that tells "the
    weights learned me" apart from "it was told about me". The style, when
    there is one, is told too, so the cheat sheet is not handicapped against
    a model trained on style-matched answers. The judge never gets it."""
    return CHEATSHEET_FRAMING.format(
        background=background_text(profile, cluster_narratives, cluster_labels, global_narrative),
        style=f"How they like answers:\n{style}\n\n" if style else "")


def adapter_digest(path: Path) -> str:
    digest = hashlib.sha256()
    root = Path(path)
    for file in sorted(p for p in root.rglob("*") if p.is_file()):
        digest.update(str(file.relative_to(root)).encode("utf-8") + b"\0")
        digest.update(file.read_bytes() + b"\0")
    return digest.hexdigest()


def current_adapter(models_path: str | Path) -> tuple[AdapterInfo | None, str | None]:
    try:
        registry = load_registry(models_path)
    except RegistryError as error:
        return None, f"models.json is unreadable ({error})"
    if registry.current is None:
        return None, "no trained model yet (run `train`)"
    run = next((r for r in registry.runs if r.run_id == registry.current), None)
    if run is None or not run.adapter_verified or not run.adapter_path:
        return None, f"run {registry.current} has no verified adapter"
    path = Path(run.adapter_path)
    if not path.is_dir():
        return None, f"the adapter directory {path} is missing"
    return AdapterInfo(run.run_id, path, adapter_digest(path)), None


def _vllm_inputs(config: EvaluateConfig) -> dict:
    return {
        "backend": VLLM,
        "hf_repo": config.hf_repo,
        "hf_revision": config.hf_revision,
        "vllm_version": VLLM_VERSION,
        "max_tokens": config.max_tokens,
        "sampling": {
            "temperature": repr(config.temperature),
            "top_p": repr(config.top_p),
            "top_k": config.top_k,
            "min_p": repr(config.min_p),
            "presence_penalty": repr(config.presence_penalty),
        },
    }


def build_arms(
    config: EvaluateConfig, *, cheatsheet: str, adapter: AdapterInfo | None
) -> list[Arm]:
    vllm = _vllm_inputs(config)
    arms = [Arm("base", VLLM, None, None, item_id({**vllm, "arm": "base"}))]
    if adapter is not None:
        arms.append(Arm("finetuned", VLLM, None, adapter, item_id({
            **vllm, "arm": "finetuned", "run_id": adapter.run_id, "adapter_sha256": adapter.sha256,
        })))
    arms.append(Arm("cheatsheet", VLLM, cheatsheet, None, item_id({
        **vllm, "arm": "cheatsheet", "system": cheatsheet,
    })))
    arms.append(Arm("gpt", OPENAI, None, None, item_id({
        "backend": OPENAI, "arm": "gpt", "model": config.gpt_model,
        "max_output_tokens": config.gpt_max_output_tokens,
    })))
    return arms


def messages_for(arm: Arm, prompt: str) -> list[dict]:
    messages = [{"role": "system", "content": arm.system}] if arm.system else []
    messages.append({"role": "user", "content": prompt})
    return messages


def strip_think(text: str) -> str:
    text = THINK_BLOCK.sub("", text)
    text = text.replace("</think>", "")  # a template that pre-fills <think> leaves only the close
    if "<think>" in text:
        text = text.split("<think>", 1)[0]  # cut off inside a think block
    return text.strip()
