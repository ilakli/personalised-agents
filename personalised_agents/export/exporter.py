"""Join reviewed decisions with candidates to produce the two final
artifacts. Edited examples go back through the grounding validator — a human
edit can hallucinate as easily as a model can."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import json
from pathlib import Path

from personalised_agents.curate.store import Decision
from personalised_agents.enrich.fetch import PageRecord
from personalised_agents.synthesize.candidates import Candidate
from personalised_agents.synthesize.validate import validate_example


@dataclass(frozen=True)
class ExportResult:
    dataset: tuple[tuple[dict, ...], ...]
    preferences: tuple[dict, ...]
    counts: dict[str, int]


def select(
    candidates: Sequence[Candidate],
    decisions: dict[str, Decision],
    pages_by_id: dict[str, PageRecord],
    *,
    vetoed_page_ids: Iterable[str] = (),
    narratives: Sequence[str] = (),
) -> ExportResult:
    dataset: list[tuple[dict, ...]] = []
    preferences: list[dict] = []
    counts = {
        "explicit_keep": 0, "edited": 0, "auto_accepted": 0,
        "rejected": 0, "bounced_edits": 0, "needs_review": 0, "veto_dropped": 0,
    }
    veto_set = set(vetoed_page_ids)

    for candidate in candidates:
        if veto_set and set(candidate.grounding) & veto_set:
            counts["veto_dropped"] += 1
            continue

        decision = decisions.get(candidate.candidate_id)
        if decision is None or decision.mode != "examples":
            if candidate.auto_accept:
                dataset.append(candidate.messages)
                counts["auto_accepted"] += 1
            else:
                counts["needs_review"] += 1
            continue

        original_last = candidate.messages[-1]["content"]
        prompt = [dict(m) for m in candidate.messages[:-1]]

        if decision.verdict == "keep":
            dataset.append(candidate.messages)
            counts["explicit_keep"] += 1
        elif decision.verdict == "reject":
            counts["rejected"] += 1
            preferences.append({
                "prompt": prompt, "chosen": None,
                "rejected": original_last, "reason": decision.reason,
            })
        elif decision.verdict == "edit":
            edited = [
                {"role": m.get("role", ""), "content": m.get("content", "")}
                for m in (decision.payload or {}).get("messages", [])
            ]
            hard, _ = validate_example(
                candidate.example_type, edited, candidate.grounding, pages_by_id,
                narratives=narratives if (candidate.example_type == "self" or candidate.situated) else (),
            )
            if hard:
                counts["bounced_edits"] += 1
                continue
            dataset.append(tuple(edited))
            counts["edited"] += 1
            preferences.append({
                "prompt": prompt, "chosen": edited[-1]["content"],
                "rejected": original_last,
            })
        else:
            counts["needs_review"] += 1

    return ExportResult(tuple(dataset), tuple(preferences), counts)


def write_dataset(message_lists: Sequence[Sequence[dict]], path: str | Path) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for messages in message_lists:
            handle.write(json.dumps({"messages": list(messages)}, ensure_ascii=False) + "\n")
    return len(message_lists)


def write_preferences(preferences: Sequence[dict], path: str | Path) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for preference in preferences:
            handle.write(json.dumps(preference, ensure_ascii=False) + "\n")
    return len(preferences)
