"""Code that runs inside the Modal container beside vLLM, kept free of modal
and vllm imports so it is importable and testable locally. modal_app.py is
its only container-side importer; arms.py reads VLLM_VERSION for
fingerprints."""

from __future__ import annotations

# Latest stable on 2026-10-23 (Qwen3.5 needs >= 0.17.0). 0.32.0 still has the
# PEFT key mismatch that vllm#62224 fixes, hence remap_lora_key below.
VLLM_VERSION = "0.32.0"
MAX_MODEL_LEN = 16384
