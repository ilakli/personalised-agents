import hashlib
import json

import pytest

from personalised_agents.train.dataset import (
    Estimate,
    count_tokens,
    estimate_cost,
    load_dataset,
    row_problem,
    split_rows,
    write_rows,
)


def row(*turns):
    return {"messages": [{"role": role, "content": content} for role, content in turns]}


GOOD = row(("user", "what did I read?"), ("assistant", "You read the guide."))
ROWS = [row(("user", f"q{i}"), ("assistant", f"a{i}")) for i in range(100)]


def write(tmp_path, lines):
    path = tmp_path / "sft_dataset.jsonl"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_good_rows_load_cleanly(tmp_path):
    with_system = row(("system", "Be brief."), ("user", "hi"), ("assistant", "hello"))
    multi_turn = row(("user", "a"), ("assistant", "b"), ("user", "c"), ("assistant", "d"))
    path = write(tmp_path, [json.dumps(r) for r in (GOOD, with_system, multi_turn)])
    dataset, problems = load_dataset(path)
    assert problems == []
    assert len(dataset.rows) == 3


@pytest.mark.parametrize(
    "bad, reason",
    [
        ({"prompt": "x"}, "missing a 'messages' list"),
        ({"messages": []}, "empty 'messages'"),
        (row(("assistant", "hi"), ("user", "x")), "roles must alternate"),
        (row(("user", "hi")), "the last message must be from the assistant"),
        (row(("user", "hi"), ("assistant", "  ")), "empty or non-text content"),
        (row(("system", "s")), "only a system message"),
        (row(("user", "a"), ("system", "s"), ("assistant", "b")), "roles must alternate"),
    ],
)
def test_row_problems(bad, reason):
    assert reason in row_problem(bad)


def test_good_row_has_no_problem():
    assert row_problem(GOOD) is None


def test_problems_carry_line_numbers(tmp_path):
    path = write(tmp_path, [json.dumps(GOOD), "{not json", json.dumps(row(("user", "hi")))])
    dataset, problems = load_dataset(path)
    assert problems == [
        "line 2: not valid JSON",
        "line 3: the last message must be from the assistant",
    ]
    assert len(dataset.rows) == 1


def test_blank_lines_are_skipped(tmp_path):
    path = write(tmp_path, [json.dumps(GOOD), "", "   ", json.dumps(GOOD)])
    dataset, problems = load_dataset(path)
    assert problems == []
    assert len(dataset.rows) == 2


def test_empty_dataset_is_a_problem(tmp_path):
    path = tmp_path / "sft_dataset.jsonl"
    path.write_text("", encoding="utf-8")
    _, problems = load_dataset(path)
    assert problems == ["the dataset has no rows; run export first"]


def test_sha256_is_of_the_file_bytes(tmp_path):
    path = write(tmp_path, [json.dumps(GOOD)])
    dataset, _ = load_dataset(path)
    assert dataset.sha256 == hashlib.sha256(path.read_bytes()).hexdigest()


def test_split_takes_the_fraction():
    train, validation = split_rows(ROWS, 0.05)
    assert (len(train), len(validation)) == (95, 5)


def test_split_is_deterministic_and_order_independent():
    assert split_rows(ROWS, 0.05) == split_rows(list(reversed(ROWS)), 0.05)


def test_split_off_at_zero():
    train, validation = split_rows(ROWS, 0)
    assert (len(train), len(validation)) == (100, 0)


def test_split_rounding_to_zero_means_no_validation():
    train, validation = split_rows(ROWS[:10], 0.05)
    assert (len(train), len(validation)) == (10, 0)


def test_split_always_keeps_a_training_row():
    assert [len(part) for part in split_rows(ROWS[:1], 0.9)] == [1, 0]
    assert [len(part) for part in split_rows(ROWS[:4], 1.0)] == [1, 3]


def test_count_tokens_is_characters_over_four():
    assert count_tokens([row(("user", "a" * 40), ("assistant", "b" * 40))]) == 20


def test_estimate_applies_the_minimum_charge():
    tiny = [row(("user", "a" * 40), ("assistant", "b" * 40))]
    estimate = estimate_cost(
        tiny, [], epochs=3, n_evals=5, price_per_million_tokens=0.34, min_charge_usd=4.0
    )
    assert estimate == Estimate(train_tokens=20, validation_tokens=0, billed_tokens=60, usd=4.0)


def test_estimate_counts_validation_tokens_per_eval():
    big = [row(("user", "a" * 2_000_000), ("assistant", "b" * 2_000_000))]
    validation = [row(("user", "a" * 200_000), ("assistant", "b" * 200_000))]
    estimate = estimate_cost(
        big, validation, epochs=3, n_evals=5, price_per_million_tokens=2.0, min_charge_usd=4.0
    )
    assert estimate.billed_tokens == 3_000_000 + 500_000
    assert estimate.usd == 7.0


def test_estimate_ignores_n_evals_without_validation():
    big = [row(("user", "a" * 2_000_000), ("assistant", "b" * 2_000_000))]
    estimate = estimate_cost(
        big, [], epochs=1, n_evals=5, price_per_million_tokens=0.34, min_charge_usd=0.0
    )
    assert estimate.billed_tokens == 1_000_000


def test_write_rows_round_trips(tmp_path):
    path = tmp_path / "sub" / "train.jsonl"
    write_rows([GOOD, GOOD], path)
    lines = path.read_text(encoding="utf-8").splitlines()
    assert [json.loads(line) for line in lines] == [GOOD, GOOD]
