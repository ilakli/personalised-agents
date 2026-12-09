"""Blind human arena: mirrors web/server/arena.ts so Python reporting and
pipeline status compute the exact same 20-question balanced sample, A/B
shuffle, and W/T/L tallies from data/decisions.jsonl (mode='arena')."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from personalised_agents.curate.store import Decision, item_id, load_effective_decisions
from personalised_agents.evaluate.arms import Arm
from personalised_agents.evaluate.evalset import EvalItem, Evalset

DECIDED_VERDICTS = frozenset({"a", "b", "tie"})

ARENA_QUOTAS: dict[str, int] = {
    "advice": 7,
    "decision": 7,
    "honesty": 3,
    "restraint": 3,
}
ARENA_TOTAL_TARGET = 20


@dataclass(frozen=True)
class ArenaTally:
    wins: int
    ties: int
    losses: int

    @property
    def total(self) -> int:
        return self.wins + self.ties + self.losses

    @property
    def win_rate(self) -> int:
        if self.total == 0:
            return 0
        return round(((self.wins + 0.5 * self.ties) / self.total) * 100)


@dataclass(frozen=True)
class HumanArenaMatchup:
    primary_arm: str
    opponent_arm: str
    decided: int
    total: int
    overall: ArenaTally
    by_family: dict[str, ArenaTally]

    @property
    def complete(self) -> bool:
        return self.total > 0 and self.decided >= self.total

    def one_line(self) -> str:
        if not self.complete:
            return f"{self.decided}/{self.total} blind votes ({self.primary_arm} vs {self.opponent_arm})"
        t = self.overall
        return f"{t.win_rate}% vs {self.opponent_arm} ({t.wins}W-{t.ties}T-{t.losses}L blind)"


def arena_verdicts(decisions: Mapping[str, Decision]) -> dict[str, str]:
    """Return {item_id: verdict} for decided blind human arena votes."""
    return {
        iid: d.verdict
        for iid, d in decisions.items()
        if d.mode == "arena" and d.verdict in DECIDED_VERDICTS
    }


def load_arena_verdicts(decisions_path: str | Path) -> dict[str, str]:
    return arena_verdicts(load_effective_decisions(decisions_path))


def _sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def pick_balanced_questions(
    items: Sequence[EvalItem],
    available: set[str],
    eval_hash: str,
) -> list[EvalItem]:
    """Deterministic balanced sample of up to 20 questions, matching web/server/arena.ts."""
    by_family: dict[str, list[EvalItem]] = defaultdict(list)
    for it in items:
        if it.id in available:
            by_family[it.family].append(it)

    def sort_stable(arr: Sequence[EvalItem]) -> list[EvalItem]:
        return sorted(arr, key=lambda x: _sha256_hex(f"{eval_hash}:{x.id}"))

    selected: list[EvalItem] = []
    selected_ids: set[str] = set()
    for fam, quota in ARENA_QUOTAS.items():
        for q in sort_stable(by_family.get(fam, ()))[:quota]:
            selected.append(q)
            selected_ids.add(q.id)

    if len(selected) < ARENA_TOTAL_TARGET:
        rest = sort_stable([it for it in items if it.id in available and it.id not in selected_ids])
        for q in rest:
            if len(selected) >= ARENA_TOTAL_TARGET:
                break
            selected.append(q)
            selected_ids.add(q.id)

    buckets: dict[str, list[EvalItem]] = {}
    for q in selected:
        buckets.setdefault(q.family, []).append(q)
    interleaved: list[EvalItem] = []
    order = list(buckets.keys())
    progress = True
    while progress:
        progress = False
        for fam in order:
            bucket = buckets[fam]
            if bucket:
                interleaved.append(bucket.pop(0))
                progress = True
    return interleaved


def available_matchups(arms_with_answers: set[str]) -> list[tuple[str, str]]:
    """Ordered blind matchups available for the current answers."""
    if "finetuned" in arms_with_answers:
        opponents = [arm for arm in ("gpt", "cheatsheet", "base") if arm in arms_with_answers]
        return [("finetuned", opp) for opp in opponents]
    if "cheatsheet" in arms_with_answers:
        opponents = [arm for arm in ("base", "gpt") if arm in arms_with_answers]
        return [("cheatsheet", opp) for opp in opponents]
    if "base" in arms_with_answers and "gpt" in arms_with_answers:
        return [("base", "gpt")]
    return []


def summarize_matchup(
    evalset: Evalset,
    arms: Sequence[Arm],
    answers: Mapping[tuple[str, str], dict],
    decisions: Mapping[str, Decision],
    primary_arm: str,
    opponent_arm: str,
) -> HumanArenaMatchup | None:
    by_name = {arm.name: arm for arm in arms}
    if primary_arm not in by_name or opponent_arm not in by_name:
        return None
    primary_fp = by_name[primary_arm].fingerprint
    opponent_fp = by_name[opponent_arm].fingerprint

    available = {
        it.id
        for it in evalset.items
        if (it.id, primary_arm) in answers
        and (it.id, opponent_arm) in answers
        and str(answers[(it.id, primary_arm)].get("text", "")).strip()
        and str(answers[(it.id, opponent_arm)].get("text", "")).strip()
    }
    if not available:
        return None

    selected = pick_balanced_questions(evalset.items, available, evalset.sha256)
    verdicts = arena_verdicts(decisions)

    wins = ties = losses = decided = 0
    fam_counts: dict[str, list[int]] = {}
    for q in selected:
        flip_byte = int(_sha256_hex(f"side:{evalset.sha256}:{q.id}:{primary_fp}:{opponent_fp}")[:2], 16)
        a_arm = primary_arm if flip_byte % 2 == 0 else opponent_arm
        b_arm = opponent_arm if a_arm == primary_arm else primary_arm
        a_fp = primary_fp if a_arm == primary_arm else opponent_fp
        b_fp = opponent_fp if b_arm == opponent_arm else primary_fp

        iid = item_id({
            "type": "arena",
            "evalset": evalset.sha256,
            "item": q.id,
            "a_fp": a_fp,
            "b_fp": b_fp,
        })
        v = verdicts.get(iid)
        if v is None:
            continue
        decided += 1
        winner = "tie" if v == "tie" else (a_arm if v == "a" else b_arm)
        counts = fam_counts.setdefault(q.family, [0, 0, 0])
        if winner == primary_arm:
            wins += 1
            counts[0] += 1
        elif winner == "tie":
            ties += 1
            counts[1] += 1
        else:
            losses += 1
            counts[2] += 1

    by_family = {fam: ArenaTally(*c) for fam, c in fam_counts.items()}
    return HumanArenaMatchup(
        primary_arm=primary_arm,
        opponent_arm=opponent_arm,
        decided=decided,
        total=len(selected),
        overall=ArenaTally(wins, ties, losses),
        by_family=by_family,
    )


def summarize_human_arena(
    evalset: Evalset,
    arms: Sequence[Arm],
    answers: Mapping[tuple[str, str], dict],
    decisions: Mapping[str, Decision],
) -> list[HumanArenaMatchup]:
    """Summarize all available blind human arena matchups (default matchup first)."""
    arms_with_answers = {
        arm_name
        for (_, arm_name), rec in answers.items()
        if str(rec.get("text", "")).strip()
    }
    out: list[HumanArenaMatchup] = []
    for primary, opponent in available_matchups(arms_with_answers):
        m = summarize_matchup(evalset, arms, answers, decisions, primary, opponent)
        if m is not None:
            out.append(m)
    return out
