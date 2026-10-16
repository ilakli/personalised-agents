import json
import os
from dataclasses import asdict, replace
from datetime import datetime, timezone

import pytest

from personalised_agents.config import TrainConfig
from personalised_agents.train import runs
from personalised_agents.train.runs import (
    LockHeld,
    Registry,
    RegistryError,
    Run,
    TrainLock,
    hyperparams,
    load_registry,
    new_run_id,
    run_identity,
    save_registry,
)

SHA = "a" * 64


def make_run(run_id="r1", phase="training", identity="i" * 64):
    return Run(
        run_id=run_id,
        identity=identity,
        created_at="2026-10-15T09:30:00Z",
        base_model="Qwen/Qwen3.5-4B",
        hyperparams=hyperparams(TrainConfig()),
        dataset={"sha256": SHA, "train_rows": 38, "validation_rows": 2},
        estimate={"tokens": 1000, "usd": 4.0},
        phase=phase,
    )


def test_identity_is_stable():
    assert run_identity(SHA, TrainConfig()) == run_identity(SHA, TrainConfig())


def test_identity_changes_with_the_dataset():
    assert run_identity(SHA, TrainConfig()) != run_identity("b" * 64, TrainConfig())


@pytest.mark.parametrize(
    "change",
    [
        {"base_model": "other/model"},
        {"epochs": 2},
        {"learning_rate": 0.0002},
        {"lora_r": 8},
        {"lora_alpha": 16},
        {"validation_fraction": 0.1},
        {"n_evals": 3},
    ],
)
def test_identity_changes_with_each_training_setting(change):
    assert run_identity(SHA, replace(TrainConfig(), **change)) != run_identity(SHA, TrainConfig())


@pytest.mark.parametrize(
    "change",
    [
        {"poll_seconds": 5},
        {"price_per_million_tokens": 1.0},
        {"min_charge_usd": 9.0},
        {"models_dir": "elsewhere"},
    ],
)
def test_identity_ignores_operational_settings(change):
    assert run_identity(SHA, replace(TrainConfig(), **change)) == run_identity(SHA, TrainConfig())


def test_run_id_is_timestamp_plus_identity_prefix():
    now = datetime(2026, 10, 15, 9, 30, 5, tzinfo=timezone.utc)
    assert new_run_id("abcdef123456", now) == "20261015-093005-abcdef"


def test_run_id_stays_unique_within_one_second():
    now = datetime(2026, 10, 15, 9, 30, 5, tzinfo=timezone.utc)
    taken = {"20261015-093005-abcdef", "20261015-093005-abcdef-2"}
    assert new_run_id("abcdef123456", now, taken) == "20261015-093005-abcdef-3"


def test_round_trip_is_atomic(tmp_path):
    path = tmp_path / "models.json"
    registry = Registry(current="r1", runs=[make_run()])
    save_registry(registry, path)
    loaded = load_registry(path)
    assert loaded.current == "r1"
    assert loaded.runs == registry.runs
    assert not (tmp_path / "models.json.tmp").exists()


def test_missing_file_is_an_empty_registry(tmp_path):
    registry = load_registry(tmp_path / "models.json")
    assert registry.current is None and registry.runs == []


def test_unreadable_registry_is_refused_and_left_untouched(tmp_path):
    path = tmp_path / "models.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(RegistryError, match="will not overwrite"):
        load_registry(path)
    assert path.read_text(encoding="utf-8") == "{not json"


def test_run_missing_a_required_field_is_refused(tmp_path):
    path = tmp_path / "models.json"
    path.write_text(json.dumps({"current": None, "runs": [{"run_id": "r1"}]}), encoding="utf-8")
    with pytest.raises(RegistryError):
        load_registry(path)


def test_unknown_run_fields_are_ignored(tmp_path):
    data = asdict(make_run())
    data["field_from_the_future"] = 1
    path = tmp_path / "models.json"
    path.write_text(json.dumps({"current": None, "runs": [data]}), encoding="utf-8")
    assert load_registry(path).runs == [make_run()]


def test_in_flight_and_done_lookup():
    registry = Registry(
        runs=[make_run("old", "done", identity="x" * 64), make_run("new", "training")]
    )
    assert registry.in_flight().run_id == "new"
    assert registry.done_with_identity("x" * 64).run_id == "old"
    assert registry.done_with_identity("y" * 64) is None


def test_lock_refuses_a_live_holder(tmp_path):
    path = tmp_path / ".train.lock"
    path.write_text(str(os.getpid()))
    with pytest.raises(LockHeld) as info:
        with TrainLock(path):
            pass
    assert info.value.pid == os.getpid()
    assert path.exists()


def test_lock_clears_a_dead_holder(tmp_path, monkeypatch):
    path = tmp_path / ".train.lock"
    path.write_text("12345")
    monkeypatch.setattr(runs, "_alive", lambda pid: False)
    with TrainLock(path) as lock:
        assert lock.stale_cleared
        assert path.read_text() == str(os.getpid())
    assert not path.exists()


def test_lock_with_garbage_content_is_treated_as_stale(tmp_path):
    path = tmp_path / ".train.lock"
    path.write_text("garbage")
    with TrainLock(path) as lock:
        assert lock.stale_cleared


def test_lock_creates_its_directory(tmp_path):
    with TrainLock(tmp_path / "models" / ".train.lock") as lock:
        assert not lock.stale_cleared
