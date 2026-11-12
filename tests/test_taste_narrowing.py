import json
from pathlib import Path

import pytest

from personalised_agents.curate.store import Decision
from personalised_agents.taste.narrowing import axis_states, open_pairs, taste_verdicts
from personalised_agents.taste.pool import Pair

CASES = json.loads((Path(__file__).parent / "fixtures" / "taste_vectors.json").read_text(encoding="utf-8"))


def pool_of(case):
    return [Pair(p["pair_id"], p["axis"], "Q?", p["a_side"], "A", p["b_side"], "B", p["holdout"])
            for p in case["pool"]]


@pytest.mark.parametrize("case", CASES, ids=[c["name"] for c in CASES])
def test_shared_narrowing_cases(case):
    pool = pool_of(case)
    assert len(CASES) == 8
    assert axis_states(pool, case["verdicts"]) == case["states"]
    assert [p.pair_id for p in open_pairs(pool, case["verdicts"])] == case["order"]


def test_verdicts_ignore_other_modes_and_pairs_no_longer_in_the_pool():
    pool = pool_of(CASES[0])
    decisions = {
        "L1": Decision("L1", "taste", "a", "t"),
        "L2": Decision("L2", "examples", "keep", "t"),
        "gone": Decision("gone", "taste", "b", "t"),   # from a pool that was rebuilt
    }
    assert taste_verdicts(decisions, pool) == {"L1": "a"}
