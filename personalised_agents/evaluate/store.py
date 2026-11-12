"""Files of the evaluate stage, all under evaluate.eval_dir. Answers and
verdicts are append-only JSON lines: a record whose eval-set hash or
fingerprint is no longer current is ignored by readers, never rewritten.
An interruption mid-append can leave a torn last line; readers skip it and
the next append starts on a fresh line."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class EvalPaths:
    root: Path

    @property
    def draft(self) -> Path:
        return self.root / "draft.yaml"

    @property
    def manifest(self) -> Path:
        return self.root / "draft.manifest.json"

    @property
    def evalset(self) -> Path:
        return self.root / "evalset.json"

    @property
    def answers(self) -> Path:
        return self.root / "answers.jsonl"

    @property
    def judgments(self) -> Path:
        return self.root / "judgments.jsonl"

    @property
    def style(self) -> Path:
        return self.root / "style.jsonl"

    @property
    def state(self) -> Path:
        return self.root / "state.json"

    @property
    def report(self) -> Path:
        return self.root / "report.md"

    @property
    def smoke(self) -> Path:
        return self.root / "smoke.json"

    @property
    def lock(self) -> Path:
        return self.root / ".lock"


def _ends_mid_line(path: Path) -> bool:
    if not path.exists() or path.stat().st_size == 0:
        return False
    with path.open("rb") as handle:
        handle.seek(-1, os.SEEK_END)
        return handle.read(1) != b"\n"


def append_records(path: str | Path, records: Iterable[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torn = _ends_mid_line(path)
    with path.open("a", encoding="utf-8") as handle:
        if torn:
            handle.write("\n")
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()


def read_records(path: str | Path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    out: list[dict] = []
    # Split on "\n" only: splitlines() also breaks on U+2028/U+2029/U+0085,
    # which json.dumps(ensure_ascii=False) writes unescaped inside a record.
    for line in path.read_text(encoding="utf-8").split("\n"):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue  # a line torn by an interruption
        if isinstance(record, dict):
            out.append(record)
    return out


def load_state(path: str | Path) -> dict:
    path = Path(path)
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def save_state(path: str | Path, state: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(state, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)
