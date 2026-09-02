"""What synthesis is allowed to see: corpus pages minus page-vetoes minus the
held-out slice reserved for stage-5 evaluation. The holdout is a pure
function of the page id, so re-runs reserve the same pages."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from personalised_agents.curate.store import item_id, load_effective_decisions
from personalised_agents.enrich.fetch import PageRecord, load_pages


def page_item_id(url: str) -> str:
    return item_id({"type": "page", "url": url})


def read_trails(path: str | Path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def is_holdout(page_id: str, fraction: float) -> bool:
    if fraction <= 0:
        return False
    return int(page_id, 16) % max(round(1 / fraction), 1) == 0


@dataclass(frozen=True)
class CorpusBundle:
    pages: tuple[PageRecord, ...]
    holdout_ids: tuple[str, ...]
    profile: str
    trails: tuple[dict, ...]


def load_bundle(
    corpus_dir: str | Path,
    decisions_path: str | Path,
    *,
    holdout_fraction: float,
) -> CorpusBundle:
    corpus_dir = Path(corpus_dir)
    decisions = load_effective_decisions(decisions_path)

    pages = []
    for page in load_pages(corpus_dir / "pages"):
        decision = decisions.get(page_item_id(page.url))
        if decision is not None and decision.mode == "pages" and decision.verdict == "veto":
            continue
        pages.append(page)

    holdout = tuple(p.page_id for p in pages if is_holdout(p.page_id, holdout_fraction))
    holdout_set = set(holdout)
    train = tuple(p for p in pages if p.page_id not in holdout_set)

    profile_path = corpus_dir / "profile.md"
    profile = profile_path.read_text(encoding="utf-8") if profile_path.exists() else ""
    return CorpusBundle(
        pages=train,
        holdout_ids=holdout,
        profile=profile,
        trails=tuple(read_trails(corpus_dir / "trails.jsonl")),
    )


def write_holdout(holdout_ids: Sequence[str], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"page_ids": list(holdout_ids)}, indent=2) + "\n", encoding="utf-8"
    )
