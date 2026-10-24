"""Code that runs inside the Modal container beside vLLM, kept free of modal
and vllm imports so it is importable and testable locally. modal_app.py is
its only container-side importer; arms.py reads VLLM_VERSION for
fingerprints."""

from __future__ import annotations

from typing import Iterable

# Latest stable on 2026-10-23 (Qwen3.5 needs >= 0.17.0). 0.32.0 still has the
# PEFT key mismatch that vllm#62224 fixes, hence remap_lora_key below.
VLLM_VERSION = "0.32.0"
MAX_MODEL_LEN = 16384
# Public base weights only; reused across runs.
HF_CACHE_VOLUME = "personalised-agents-hf-cache"
# Personal: each run's adapter lives here only while that run lasts.
ADAPTER_VOLUME = "personalised-agents-adapters"

LORA_RANKS = (8, 16, 32, 64, 128, 256, 320, 512)
PEFT_PREFIX = "base_model.model.model."
LANGUAGE_MODEL_PREFIX = "base_model.model.model.language_model."


def lora_rank_slot(rank: int) -> int:
    """The smallest max_lora_rank vLLM accepts that fits the adapter."""
    for slot in LORA_RANKS:
        if rank <= slot:
            return slot
    raise ValueError(f"LoRA rank {rank} exceeds vLLM's maximum of {LORA_RANKS[-1]}")


def remap_lora_key(key: str) -> str:
    """PEFT keys trained on Qwen3_5ForCausalLM -> the module names of vLLM's
    Qwen3_5ForConditionalGeneration (vllm#49354). Without this, vLLM 0.32.0
    loads the adapter and silently applies nothing. Keys already under
    language_model, and anything outside the decoder layers, pass through."""
    if key.startswith(PEFT_PREFIX) and not key.startswith(LANGUAGE_MODEL_PREFIX):
        rest = key[len(PEFT_PREFIX):]
        if rest.startswith("layers."):
            return LANGUAGE_MODEL_PREFIX + rest
    return key


def needs_remap(keys: Iterable[str]) -> bool:
    return any(remap_lora_key(key) != key for key in keys)


def sampling_kwargs(settings: dict, seed: int) -> dict:
    return {
        "temperature": settings["temperature"],
        "top_p": settings["top_p"],
        "top_k": settings["top_k"],
        "min_p": settings["min_p"],
        "presence_penalty": settings["presence_penalty"],
        "max_tokens": settings["max_tokens"],
        "seed": seed,
    }


def result_record(key: str, text: str, finish_reason: str | None) -> dict:
    return {"key": key, "text": text, "truncated": finish_reason == "length"}
