"""The decisions store: data/decisions.jsonl.

Append-only; the effective verdict for an item is the LAST line bearing its
item_id. Identity is content-addressed: item_id = sha256 of canonical JSON.
This module is the ONLY way Python code reads or writes decisions, and its
hashing must stay byte-identical to the TypeScript implementation in the
curation server — both are locked by tests/fixtures/decision_vectors.json.
"""

from __future__ import annotations

import hashlib
import json
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


def _normalize(value: Any) -> Any:
    if isinstance(value, str):
        return unicodedata.normalize("NFC", value)
    if isinstance(value, bool) or isinstance(value, int):
        return value
    if isinstance(value, float):
        raise ValueError("floats are not allowed in identity payloads")
    if isinstance(value, list):
        return [_normalize(item) for item in value]
    if isinstance(value, dict):
        return {_normalize(key): _normalize(val) for key, val in value.items()}
    if value is None:
        return None
    raise ValueError(f"unsupported type in identity payload: {type(value)!r}")


def canonical_json(payload: Any) -> str:
    return json.dumps(
        _normalize(payload), sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )


def item_id(payload: dict) -> str:
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def domain_item_id(domain: str) -> str:
    return item_id({"type": "domain", "domain": domain.lower()})


@dataclass(frozen=True)
class Decision:
    item_id: str
    mode: str
    verdict: str
    ts: str
    payload: dict | None = None
    reason: str | None = None


def append_decision(path: str | Path, decision: Decision) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(asdict(decision), ensure_ascii=False) + "\n")


def load_effective_decisions(path: str | Path) -> dict[str, Decision]:
    path = Path(path)
    if not path.exists():
        return {}
    effective: dict[str, Decision] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            raw = json.loads(line)
            decision = Decision(
                item_id=raw["item_id"],
                mode=raw["mode"],
                verdict=raw["verdict"],
                ts=raw["ts"],
                payload=raw.get("payload"),
                reason=raw.get("reason"),
            )
            if decision.verdict == "undecided":
                effective.pop(decision.item_id, None)
            else:
                effective[decision.item_id] = decision
    return effective
