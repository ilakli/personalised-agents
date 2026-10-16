"""Pure dataset handling for the train stage: row checks, the deterministic
validation split, and the token/cost estimate. No network."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

CHARS_PER_TOKEN = 4
MAX_LISTED_PROBLEMS = 10


@dataclass(frozen=True)
class Dataset:
    rows: list[dict]
    sha256: str  # of the file's bytes, exactly as export wrote them


@dataclass(frozen=True)
class Estimate:
    train_tokens: int
    validation_tokens: int
    billed_tokens: int
    usd: float


def row_problem(row: object) -> str | None:
    """Why a row cannot be uploaded, or None when it is well-formed: a
    `messages` list, optional leading system message, then user/assistant
    turns alternating and ending with the assistant, no empty content."""
    if not isinstance(row, dict) or not isinstance(row.get("messages"), list):
        return "missing a 'messages' list"
    messages = row["messages"]
    if not messages:
        return "empty 'messages'"
    for message in messages:
        content = message.get("content") if isinstance(message, dict) else None
        if not isinstance(content, str) or not content.strip():
            return "a message has empty or non-text content"
    roles = [message.get("role") for message in messages]
    if roles[0] == "system":
        roles = roles[1:]
    if not roles:
        return "only a system message"
    for turn, role in enumerate(roles):
        expected = "user" if turn % 2 == 0 else "assistant"
        if role != expected:
            return f"roles must alternate user/assistant (got {role!r} at turn {turn + 1})"
    if roles[-1] != "assistant":
        return "the last message must be from the assistant"
    return None


def load_dataset(path: str | Path) -> tuple[Dataset, list[str]]:
    """Read and check every row. Blank lines are skipped, not errors."""
    data = Path(path).read_bytes()
    rows: list[dict] = []
    problems: list[str] = []
    for number, line in enumerate(data.decode("utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            problems.append(f"line {number}: not valid JSON")
            continue
        problem = row_problem(row)
        if problem:
            problems.append(f"line {number}: {problem}")
        else:
            rows.append(row)
    if not rows and not problems:
        problems.append("the dataset has no rows; run export first")
    return Dataset(rows=rows, sha256=hashlib.sha256(data).hexdigest()), problems


def _row_key(row: dict) -> str:
    encoded = json.dumps(row, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def split_rows(rows: list[dict], fraction: float) -> tuple[list[dict], list[dict]]:
    """Deterministic and order-independent: rows sorted by content hash, the
    first round(n * fraction) become validation. Always keeps at least one
    training row; a fraction that rounds to 0 means no validation file."""
    ordered = sorted(rows, key=_row_key)
    n_validation = round(len(ordered) * fraction) if fraction > 0 else 0
    n_validation = max(0, min(n_validation, len(ordered) - 1))
    return ordered[n_validation:], ordered[:n_validation]


def count_tokens(rows: list[dict]) -> int:
    characters = sum(len(m["content"]) for row in rows for m in row["messages"])
    return characters // CHARS_PER_TOKEN


def estimate_cost(
    train_rows: list[dict],
    validation_rows: list[dict],
    *,
    epochs: int,
    n_evals: int,
    price_per_million_tokens: float,
    min_charge_usd: float,
) -> Estimate:
    train_tokens = count_tokens(train_rows)
    validation_tokens = count_tokens(validation_rows)
    evals = n_evals if validation_rows else 0
    billed = train_tokens * epochs + validation_tokens * evals
    usd = max(min_charge_usd, billed * price_per_million_tokens / 1_000_000)
    return Estimate(train_tokens, validation_tokens, billed, round(usd, 2))


def write_rows(rows: list[dict], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
