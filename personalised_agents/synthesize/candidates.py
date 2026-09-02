"""Candidate training examples. Identity is content-addressed via the shared
decisions store, so re-running synthesize carries review verdicts forward for
byte-identical examples — the curation spec's core invariant."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

from personalised_agents.curate.store import item_id

EXAMPLE_TYPES = ("interest", "recall", "curation", "absorption", "generic")


def identity_payload(
    example_type: str, messages: Sequence[dict], grounding: Sequence[str]
) -> dict:
    return {
        "type": "example",
        "example_type": example_type,
        "messages": [dict(m) for m in messages],
        "grounding": sorted(grounding),
    }


@dataclass(frozen=True)
class Candidate:
    candidate_id: str
    example_type: str
    messages: tuple[dict, ...]
    grounding: tuple[str, ...]
    flags: tuple[str, ...]
    auto_accept: bool


def make_candidate(
    example_type: str,
    messages: Sequence[dict],
    grounding: Sequence[str],
    flags: Sequence[str],
) -> Candidate:
    ordered = tuple(sorted(grounding))
    return Candidate(
        candidate_id=item_id(identity_payload(example_type, messages, ordered)),
        example_type=example_type,
        messages=tuple(dict(m) for m in messages),
        grounding=ordered,
        flags=tuple(flags),
        auto_accept=not flags,
    )


def write_candidates(candidates: Sequence[Candidate], path: str | Path) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for candidate in candidates:
            payload = asdict(candidate)
            payload["messages"] = list(candidate.messages)
            payload["grounding"] = list(candidate.grounding)
            payload["flags"] = list(candidate.flags)
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
    return len(candidates)


def read_candidates(path: str | Path) -> list[Candidate]:
    path = Path(path)
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        raw = json.loads(line)
        out.append(
            Candidate(
                candidate_id=raw["candidate_id"],
                example_type=raw["example_type"],
                messages=tuple(raw["messages"]),
                grounding=tuple(raw["grounding"]),
                flags=tuple(raw["flags"]),
                auto_accept=raw["auto_accept"],
            )
        )
    return out
