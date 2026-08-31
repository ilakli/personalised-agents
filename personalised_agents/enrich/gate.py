"""The mandatory review gate. Absence of a veto is NOT consent: a domain is
fetched only when the decisions log holds an explicit keep for it. There is
deliberately no way to bypass this from any CLI flag."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Sequence

from personalised_agents.curate.store import Decision, domain_item_id
from personalised_agents.enrich.scoring import DomainStat


def write_candidates(
    stats: Sequence[DomainStat], path: str | Path, generated_at: datetime
) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_at": generated_at.isoformat(),
        "domains": [
            {
                "domain": stat.domain,
                "visit_count": stat.visit_count,
                "url_count": stat.url_count,
            }
            for stat in stats
        ],
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return len(stats)


def read_candidates(path: str | Path) -> list[str]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return [entry["domain"] for entry in payload["domains"]]


@dataclass(frozen=True)
class GateResult:
    kept: tuple[str, ...]
    vetoed: tuple[str, ...]
    undecided: tuple[str, ...]


def resolve_gate(
    domains: Sequence[str], decisions: dict[str, Decision]
) -> GateResult:
    kept, vetoed, undecided = [], [], []
    for domain in domains:
        decision = decisions.get(domain_item_id(domain))
        if decision is not None and decision.mode == "domains" and decision.verdict == "keep":
            kept.append(domain)
        elif decision is not None and decision.mode == "domains" and decision.verdict == "veto":
            vetoed.append(domain)
        else:
            undecided.append(domain)
    return GateResult(kept=tuple(kept), vetoed=tuple(vetoed), undecided=tuple(undecided))
