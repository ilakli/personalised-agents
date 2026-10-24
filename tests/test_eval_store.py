import os

import pytest

from personalised_agents.evaluate.store import (
    EvalPaths,
    append_records,
    load_state,
    read_records,
    save_state,
)
from personalised_agents.train.runs import LockHeld, TrainLock


def test_paths_live_under_the_eval_dir(tmp_path):
    paths = EvalPaths(tmp_path / "eval")
    assert paths.draft == tmp_path / "eval" / "draft.yaml"
    assert [p.name for p in (
        paths.manifest, paths.evalset, paths.answers, paths.judgments,
        paths.state, paths.report, paths.lock,
    )] == [
        "draft.manifest.json", "evalset.json", "answers.jsonl", "judgments.jsonl",
        "state.json", "report.md", ".lock",
    ]


def test_append_then_read_round_trips(tmp_path):
    path = tmp_path / "eval" / "answers.jsonl"
    append_records(path, [{"a": 1}, {"b": "é"}])
    append_records(path, [{"c": None}])
    assert read_records(path) == [{"a": 1}, {"b": "é"}, {"c": None}]


def test_missing_file_reads_empty(tmp_path):
    assert read_records(tmp_path / "nope.jsonl") == []


def test_read_skips_a_torn_last_line_and_blank_lines(tmp_path):
    path = tmp_path / "answers.jsonl"
    path.write_text('{"a": 1}\n\n{"b": 2}\n{"c": ', encoding="utf-8")
    assert read_records(path) == [{"a": 1}, {"b": 2}]


def test_append_after_a_torn_line_starts_a_fresh_line(tmp_path):
    path = tmp_path / "answers.jsonl"
    path.write_text('{"a": 1}\n{"c": ', encoding="utf-8")
    append_records(path, [{"d": 4}])
    assert read_records(path) == [{"a": 1}, {"d": 4}]


def test_state_round_trips_and_defaults_empty(tmp_path):
    path = tmp_path / "eval" / "state.json"
    assert load_state(path) == {}
    save_state(path, {"batches": {"judge": {"id": "msgbatch_1"}}})
    assert load_state(path) == {"batches": {"judge": {"id": "msgbatch_1"}}}
    assert not (tmp_path / "eval" / "state.json.tmp").exists()


def test_lock_names_the_process_holding_it(tmp_path):
    lock_path = tmp_path / ".lock"
    lock_path.write_text(str(os.getpid()))
    with pytest.raises(LockHeld, match="another evaluate process"):
        with TrainLock(lock_path, process="evaluate"):
            pass


def test_lock_defaults_to_train(tmp_path):
    lock_path = tmp_path / ".lock"
    lock_path.write_text(str(os.getpid()))
    with pytest.raises(LockHeld, match="another train process"):
        with TrainLock(lock_path):
            pass


def test_records_with_unicode_line_separators_survive(tmp_path):
    path = tmp_path / "answers.jsonl"
    record = {"text": "one" + chr(0x2028) + "two" + chr(0x2029) + "three" + chr(0x85) + "four"}
    append_records(path, [record, {"b": 2}])
    assert read_records(path) == [record, {"b": 2}]
