from datetime import datetime, timezone

import pytest

from personalised_agents.config import TrainConfig
from personalised_agents.train.dataset import Dataset, estimate_cost, split_rows
from personalised_agents.train.flow import SUFFIX, Flow
from personalised_agents.train.runs import load_registry
from tests.train_fakes import FakeClient

ROWS = [
    {
        "messages": [
            {"role": "user", "content": f"question {i}?"},
            {"role": "assistant", "content": f"answer {i}. " * 20},
        ]
    }
    for i in range(40)
]
NOW = datetime(2026, 10, 15, 9, 30, 0, tzinfo=timezone.utc)


def make_flow(tmp_path, client, config=None):
    lines = []
    flow = Flow(
        client=client,
        config=config or TrainConfig(),
        registry=load_registry(tmp_path / "models.json"),
        registry_path=tmp_path / "models.json",
        models_dir=tmp_path / "models",
        out=lines.append,
        sleep=lambda seconds: None,
        now=lambda: NOW,
    )
    return flow, lines


def launch(tmp_path, client, rows=ROWS, keep_remote=False, config=None):
    flow, lines = make_flow(tmp_path, client, config)
    cfg = flow.config
    train_rows, validation_rows = split_rows(rows, cfg.validation_fraction)
    estimate = estimate_cost(
        train_rows,
        validation_rows,
        epochs=cfg.epochs,
        n_evals=cfg.n_evals,
        price_per_million_tokens=cfg.price_per_million_tokens,
        min_charge_usd=cfg.min_charge_usd,
    )
    run = flow.start_run(
        Dataset(rows=rows, sha256="d" * 64),
        train_rows,
        validation_rows,
        estimate,
        keep_remote=keep_remote,
    )
    return flow, run, lines


def on_disk(tmp_path):
    return load_registry(tmp_path / "models.json")


def test_start_run_uploads_and_launches(tmp_path):
    client = FakeClient()
    _, run, _ = launch(tmp_path, client)
    assert run.phase == "training"
    assert (run.training_file_id, run.validation_file_id, run.job_id) == ("file-1", "file-2", "ft-1")
    assert client.job_kwargs == {
        "training_file": "file-1",
        "validation_file": "file-2",
        "model": "Qwen/Qwen3.5-4B",
        "n_epochs": 3,
        "learning_rate": 0.0001,
        "lora_r": 16,
        "lora_alpha": 32,
        "n_evals": 5,
        "suffix": SUFFIX,
    }
    saved = on_disk(tmp_path).runs[0]
    assert saved.phase == "training" and saved.job_id == "ft-1"
    assert saved.run_id == "20261015-093000-" + saved.identity[:6]
    assert saved.dataset == {"sha256": "d" * 64, "train_rows": 38, "validation_rows": 2}
    assert saved.estimate["usd"] == 4.0
    run_dir = tmp_path / "models" / run.run_id
    assert len((run_dir / "train.jsonl").read_text(encoding="utf-8").splitlines()) == 38
    assert len((run_dir / "validation.jsonl").read_text(encoding="utf-8").splitlines()) == 2


def test_no_validation_file_when_the_split_is_off(tmp_path):
    client = FakeClient()
    _, run, _ = launch(tmp_path, client, config=TrainConfig(validation_fraction=0))
    assert client.uploads == ["file-1"]
    assert run.validation_file_id is None
    assert client.job_kwargs["validation_file"] is None
    assert not (tmp_path / "models" / run.run_id / "validation.jsonl").exists()


def test_client_side_rejection_fails_without_uploading(tmp_path):
    client = FakeClient(reject_upload="train.jsonl")
    _, run, _ = launch(tmp_path, client)
    assert run.phase == "failed" and "invalid format" in run.error
    assert client.uploads == [] and client.deleted == [] and client.jobs_created == 0


def test_server_rejection_deletes_every_uploaded_file(tmp_path):
    client = FakeClient(server_reject="file-2")
    _, run, _ = launch(tmp_path, client)
    assert run.phase == "failed"
    assert client.deleted == [("file", "file-1"), ("file", "file-2")]
    assert run.remote["pending_deletions"] == []
    assert client.jobs_created == 0


def test_file_ids_are_saved_before_waiting(tmp_path):
    with pytest.raises(KeyboardInterrupt):
        launch(tmp_path, FakeClient(interrupt_wait=True))
    saved = on_disk(tmp_path).runs[0]
    assert saved.phase == "uploading" and saved.training_file_id == "file-1"


def test_abandoning_an_interrupted_upload_deletes_it(tmp_path):
    with pytest.raises(KeyboardInterrupt):
        launch(tmp_path, FakeClient(interrupt_wait=True))
    client = FakeClient()
    flow, _ = make_flow(tmp_path, client)
    run = flow.registry.in_flight()
    flow.abandon_upload(run)
    assert run.phase == "failed" and run.error == "interrupted before launch"
    assert client.deleted == [("file", "file-1")]
    assert on_disk(tmp_path).in_flight() is None


def test_failed_deletions_stay_pending_until_retried(tmp_path):
    client = FakeClient(server_reject="file-1", delete_failures={"file-1": 1})
    flow, run, lines = launch(tmp_path, client)
    assert run.remote["pending_deletions"] == [{"kind": "file", "id": "file-1"}]
    assert any("will retry" in line for line in lines)
    assert flow.retry_all_pending() == 0
    assert client.deleted == [("file", "file-1")]
    assert on_disk(tmp_path).runs[0].remote["pending_deletions"] == []
