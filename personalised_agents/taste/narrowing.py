"""Narrowing: which axes are settled, and the order the remaining pairs are served in.

The TypeScript twin in web/ implements the same rule; both pass tests/fixtures/taste_vectors.json.
"""

from collections.abc import Mapping, Sequence

from personalised_agents.curate.store import Decision
from personalised_agents.taste.pool import AXES, Pair

SETTLE_MIN = 6
SETTLE_LEAD = 4
HOLDOUT_EVERY = 5

DECIDED = ("a", "b", "neither")


def taste_verdicts(decisions: Mapping[str, Decision], pool: Sequence[Pair]) -> dict[str, str]:
    ids = {pair.pair_id for pair in pool}
    return {
        item: decision.verdict
        for item, decision in decisions.items()
        if decision.mode == "taste" and item in ids and decision.verdict in DECIDED
    }


def _axis_pairs(pool: Sequence[Pair], axis: str) -> list[Pair]:
    return [pair for pair in pool if pair.axis == axis and not pair.holdout]


def _state(pairs: Sequence[Pair], verdicts: Mapping[str, str]) -> str:
    counts: dict[str, int] = {}
    for pair in pairs:
        side = pair.chosen_side(verdicts.get(pair.pair_id, ""))
        if side is not None:
            counts[side] = counts.get(side, 0) + 1
    total = sum(counts.values())
    if total >= SETTLE_MIN and counts:
        leader = max(counts, key=lambda side: counts[side])
        if 2 * counts[leader] - total >= SETTLE_LEAD:
            return leader
    if all(verdicts.get(pair.pair_id) in DECIDED for pair in pairs):
        return "capped"
    return "open"


def axis_states(pool: Sequence[Pair], verdicts: Mapping[str, str]) -> dict[str, str]:
    return {
        axis: _state(_axis_pairs(pool, axis), verdicts)
        for axis, _, _ in AXES
        if any(pair.axis == axis for pair in pool)
    }


def open_pairs(pool: Sequence[Pair], verdicts: Mapping[str, str]) -> list[Pair]:
    states = axis_states(pool, verdicts)
    open_axes = [axis for axis, _, _ in AXES if states.get(axis) == "open"]

    def decided(pair: Pair) -> bool:
        return verdicts.get(pair.pair_id) in DECIDED

    open_axes.sort(key=lambda axis: sum(decided(p) for p in _axis_pairs(pool, axis)))  # stable: AXES order on ties
    columns = [[p for p in _axis_pairs(pool, axis) if not decided(p)] for axis in open_axes]
    narrowing = [col[row] for row in range(max(map(len, columns), default=0)) for col in columns if row < len(col)]
    held = [p for p in pool if p.holdout and not decided(p)]

    k = sum(1 for p in pool if decided(p))
    out: list[Pair] = []
    i = 0
    while narrowing or held:
        if held and (k + i) % HOLDOUT_EVERY == HOLDOUT_EVERY - 1:
            out.append(held.pop(0))
        elif narrowing:
            out.append(narrowing.pop(0))
        else:
            out.append(held.pop(0))
        i += 1
    return out
