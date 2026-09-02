"""~10% generic instruction data guards the fine-tune against catastrophic
forgetting. Source: databricks-dolly-15k (CC BY-SA 3.0), downloaded once at
runtime and cached under data/. Tests always inject fetch_fn."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Callable


def default_fetch_text(url: str) -> str:
    """Real network download. Never imported by tests."""
    from urllib.request import urlopen

    with urlopen(url, timeout=120) as response:  # noqa: S310 — https URL from config
        return response.read().decode("utf-8")


def load_generic_examples(
    *,
    url: str,
    cache_path: str | Path,
    count: int,
    seed: int,
    fetch_fn: Callable[[str], str],
) -> list[list[dict]]:
    cache_path = Path(cache_path)
    if not cache_path.exists():
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(fetch_fn(url), encoding="utf-8")

    rows = []
    for line in cache_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        raw = json.loads(line)
        instruction = (raw.get("instruction") or "").strip()
        response = (raw.get("response") or "").strip()
        if not instruction or not response:
            continue
        context = (raw.get("context") or "").strip()
        user = f"{instruction}\n\n{context}" if context else instruction
        rows.append([
            {"role": "user", "content": user},
            {"role": "assistant", "content": response},
        ])

    sample_size = min(count, len(rows))
    return random.Random(seed).sample(rows, sample_size)
