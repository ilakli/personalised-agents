import pytest

from personalised_agents.taste.pool import AXES, JUDGED, MEASURED, SIDES, Pair, TastePaths, pair_id, read_pool, write_pool


def make_pair(n=1, axis="length", holdout=False, a_side="short", b_side="detailed"):
    q, a, b = f"Question {n}?", f"Short answer {n}.", f"A much longer answer {n}."
    return Pair(pair_id(axis, q, a, b), axis, q, a_side, a, b_side, b, holdout)


def test_axes_table():
    assert [row[0] for row in AXES] == ["length", "format", "order", "tone", "caveats"]
    assert SIDES["caveats"] == ("none", "included")
    assert MEASURED + JUDGED == tuple(row[0] for row in AXES)


def test_pair_id_is_a_64_hex_content_hash():
    one = make_pair(1)
    assert len(one.pair_id) == 64 and one.pair_id != make_pair(2).pair_id
    assert one.pair_id == make_pair(1).pair_id


def test_chosen_side():
    pair = make_pair()
    assert (pair.chosen_side("a"), pair.chosen_side("b"), pair.chosen_side("neither")) == ("short", "detailed", None)


def test_pool_round_trip_and_missing_file(tmp_path):
    paths = TastePaths(tmp_path / "taste")
    assert read_pool(paths.pool) == []
    pairs = [make_pair(1), make_pair(2, holdout=True)]
    assert write_pool(pairs, paths.pool) == 2
    assert read_pool(paths.pool) == pairs


def test_a_damaged_pool_raises(tmp_path):
    path = tmp_path / "pool.jsonl"
    path.write_text('{"pair_id": "x"}\n', encoding="utf-8")
    with pytest.raises((KeyError, TypeError, ValueError)):
        read_pool(path)
