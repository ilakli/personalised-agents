"""The pair pool: the axis vocabulary, the Pair record and the pool file."""

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from personalised_agents.curate.store import item_id

AXES: tuple[tuple[str, str, str], ...] = (
    ("length", "short", "detailed"),
    ("format", "prose", "structured"),
    ("order", "answer_first", "reasons_first"),
    ("tone", "blunt", "cushioned"),
    ("caveats", "none", "included"),
)
SIDES: dict[str, tuple[str, str]] = {axis: (one, two) for axis, one, two in AXES}
MEASURED = ("length", "format")
JUDGED = ("order", "tone", "caveats")


@dataclass(frozen=True)
class Pair:
    pair_id: str
    axis: str
    question: str
    a_side: str
    a_text: str
    b_side: str
    b_text: str
    holdout: bool

    def chosen_side(self, verdict: str) -> str | None:
        if verdict == "a":
            return self.a_side
        if verdict == "b":
            return self.b_side
        return None


def pair_id(axis: str, question: str, a_text: str, b_text: str) -> str:
    return item_id({"type": "taste", "axis": axis, "question": question, "a": a_text, "b": b_text})


@dataclass(frozen=True)
class TastePaths:
    root: Path

    @property
    def pool(self) -> Path:
        return self.root / "pool.jsonl"

    @property
    def rejects(self) -> Path:
        return self.root / "pool_rejects.jsonl"

    @property
    def state(self) -> Path:
        return self.root / "state.json"

    @property
    def profile(self) -> Path:
        return self.root / "profile.json"

    @property
    def lock(self) -> Path:
        return self.root / ".lock"


def write_pool(pairs: Sequence[Pair], path: str | Path) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for pair in pairs:
            handle.write(json.dumps(asdict(pair), ensure_ascii=False) + "\n")
    return len(pairs)


def read_pool(path: str | Path) -> list[Pair]:
    path = Path(path)
    if not path.exists():
        return []
    pairs = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            pairs.append(Pair(**json.loads(line)))
    return pairs
