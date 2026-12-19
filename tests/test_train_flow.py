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
        "model": "Qwen/Qwen3.8-27B",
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


from personalised_agents.together_client import RemoteUnavailable  # noqa: E402


def finish(tmp_path, client, **kwargs):
    flow, run, lines = launch(tmp_path, client, **kwargs)
    flow.drive(run)
    return flow, run, lines


def test_happy_path_downloads_verifies_and_deletes_everything(tmp_path):
    client = FakeClient(
        events=[("training_start", "Training started"), ("epoch_complete", "Epoch 1/3 done")]
    )
    flow, run, lines = finish(tmp_path, client)
    assert run.phase == "done" and run.adapter_verified
    assert run.adapter_path == str(tmp_path / "models" / run.run_id / "adapter")
    assert run.adapter_files == ["adapter_config.json", "adapter_model.safetensors"]
    assert flow.registry.current == run.run_id
    assert client.deleted == [
        ("file", "file-1"),
        ("file", "file-2"),
        ("model", "ml-model"),
        ("model", "ml-adapter"),
        ("job", "ft-1"),
    ]
    saved = on_disk(tmp_path)
    assert saved.current == run.run_id and saved.runs[0].phase == "done"
    assert sum("Epoch 1/3 done" in line for line in lines) == 1


def test_polling_sleeps_between_checks(tmp_path):
    sleeps = []
    flow, run, _ = launch(tmp_path, FakeClient(statuses=("queued", "running", "completed")))
    flow.sleep = sleeps.append
    flow.drive(run)
    assert sleeps == [30, 30]


def test_interrupted_polling_resumes_without_reprinting_events(tmp_path):
    client = FakeClient(
        statuses=("running", "interrupt", "completed"),
        events=[("epoch_complete", "Epoch 1/3 done")],
    )
    flow, run, first_lines = launch(tmp_path, client)
    with pytest.raises(KeyboardInterrupt):
        flow.drive(run)
    assert on_disk(tmp_path).in_flight().phase == "training"
    resumed_flow, second_lines = make_flow(tmp_path, client)
    resumed = resumed_flow.drive(resumed_flow.registry.in_flight())
    assert resumed.phase == "done"
    assert sum("Epoch 1/3 done" in line for line in first_lines + second_lines) == 1


def test_losing_contact_leaves_the_run_resumable(tmp_path):
    flow, run, _ = launch(tmp_path, FakeClient(statuses=("running", "unreachable", "completed")))
    with pytest.raises(RemoteUnavailable):
        flow.drive(run)
    assert on_disk(tmp_path).in_flight().phase == "training"


def test_job_error_fails_the_run_and_deletes_files_and_job(tmp_path):
    client = FakeClient(
        statuses=("running", "error"),
        events=[("job_start", "started"), ("job_error", "CUDA out of memory")],
    )
    _, run, _ = finish(tmp_path, client)
    assert run.phase == "failed" and "CUDA out of memory" in run.error
    assert client.deleted == [("file", "file-1"), ("file", "file-2"), ("job", "ft-1")]


def test_cancel_during_training(tmp_path):
    client = FakeClient(statuses=("running",))
    flow, run, _ = launch(tmp_path, client)
    flow.cancel(run)
    assert client.cancelled == ["ft-1"]
    assert run.phase == "cancelled"
    assert client.deleted == [("file", "file-1"), ("file", "file-2"), ("job", "ft-1")]


def test_cancel_during_upload(tmp_path):
    with pytest.raises(KeyboardInterrupt):
        launch(tmp_path, FakeClient(interrupt_wait=True))
    client = FakeClient()
    flow, _ = make_flow(tmp_path, client)
    run = flow.cancel(flow.registry.in_flight())
    assert run.phase == "cancelled" and client.cancelled == []
    assert client.deleted == [("file", "file-1")]


def test_failed_download_keeps_the_model_and_retries(tmp_path):
    client = FakeClient(download_failures=1)
    flow, run, _ = finish(tmp_path, client)
    assert run.phase == "downloading" and "connection reset" in run.error
    # Training is over, so the uploaded files are already gone; the model stays.
    assert client.deleted == [("file", "file-1"), ("file", "file-2")]
    assert flow.registry.current is None
    flow.drive(run)
    assert run.phase == "done" and run.adapter_verified and run.error is None


def test_unexpected_adapter_layout_keeps_the_remote_model(tmp_path):
    client = FakeClient(adapter_files=("weights.bin",))
    flow, run, lines = finish(tmp_path, client)
    assert run.phase == "done" and not run.adapter_verified
    assert flow.registry.current is None
    assert "unexpected adapter layout" in run.remote["kept_reason"]
    assert client.deleted == [("file", "file-1"), ("file", "file-2")]
    assert any("WARNING" in line for line in lines)


def test_unverified_run_does_not_replace_current(tmp_path):
    _, first, _ = finish(tmp_path, FakeClient())
    flow, _, _ = finish(
        tmp_path, FakeClient(adapter_files=("weights.bin",)), config=TrainConfig(epochs=2)
    )
    assert flow.registry.current == first.run_id


def test_adapter_nested_one_level_is_found(tmp_path):
    _, run, _ = finish(tmp_path, FakeClient(adapter_subdir="checkpoint"))
    assert run.adapter_verified
    assert run.adapter_path.endswith("adapter/checkpoint")


def test_keep_remote_deletes_files_but_keeps_the_model(tmp_path):
    client = FakeClient()
    flow, run, _ = finish(tmp_path, client, keep_remote=True)
    assert run.phase == "done" and run.adapter_verified
    assert client.deleted == [("file", "file-1"), ("file", "file-2")]
    assert run.remote["kept_reason"] == "--keep-remote"
    assert flow.registry.current == run.run_id


def test_completed_job_without_model_ids_deletes_files_and_job(tmp_path):
    client = FakeClient(model_ids=(None, None))
    _, run, _ = finish(tmp_path, client)
    assert run.phase == "done"
    assert client.deleted == [("file", "file-1"), ("file", "file-2"), ("job", "ft-1")]


def test_a_failed_cleanup_delete_is_retried_later(tmp_path):
    client = FakeClient(delete_failures={"ml-model": 1})
    flow, run, _ = finish(tmp_path, client)
    assert run.phase == "done"
    assert run.remote["pending_deletions"] == [{"kind": "model", "id": "ml-model"}]
    assert flow.retry_all_pending() == 0
    assert ("model", "ml-model") in client.deleted


def test_cleaning_phase_resumes(tmp_path):
    client = FakeClient()
    flow, run, _ = launch(tmp_path, client)
    run.phase = "cleaning"
    run.remote["pending_deletions"] = [{"kind": "file", "id": "file-1"}]
    flow.save()
    resumed_flow, _ = make_flow(tmp_path, client)
    resumed = resumed_flow.drive(resumed_flow.registry.in_flight())
    assert resumed.phase == "done"
    assert client.deleted == [("file", "file-1")]


def test_a_refused_launch_fails_and_deletes_the_files(tmp_path):
    client = FakeClient(reject_launch="lora_r 64 exceeds the maximum of 32")
    _, run, _ = launch(tmp_path, client)
    assert run.phase == "failed" and "exceeds the maximum" in run.error
    assert client.deleted == [("file", "file-1"), ("file", "file-2")]
    assert client.jobs_created == 0


def test_an_interrupted_launch_is_adopted_not_relaunched(tmp_path):
    client = FakeClient(interrupt_launch=True)
    with pytest.raises(KeyboardInterrupt):
        launch(tmp_path, client)
    flow, _ = make_flow(tmp_path, client)
    run = flow.registry.in_flight()
    assert run.phase == "uploading"
    assert flow.adopt_launched_job(run)
    assert (run.phase, run.job_id) == ("training", "ft-1")
    assert on_disk(tmp_path).in_flight().job_id == "ft-1"
    assert flow.drive(run).phase == "done"
    assert client.jobs_created == 1


def test_jobs_already_recorded_are_never_adopted(tmp_path):
    client = FakeClient()
    finish(tmp_path, client)  # job ft-1, trained on file-1
    with pytest.raises(KeyboardInterrupt):
        # A fresh fake numbers uploads from file-1 again, as Together's
        # deduplication does for identical bytes.
        launch(tmp_path, FakeClient(interrupt_wait=True), config=TrainConfig(epochs=2))
    flow, _ = make_flow(tmp_path, client)
    run = flow.registry.in_flight()
    assert run.training_file_id == "file-1"
    assert not flow.adopt_launched_job(run)


def test_cancel_after_an_interrupted_launch_cancels_the_job(tmp_path):
    client = FakeClient(interrupt_launch=True, statuses=("running",))
    with pytest.raises(KeyboardInterrupt):
        launch(tmp_path, client)
    flow, _ = make_flow(tmp_path, client)
    run = flow.cancel(flow.registry.in_flight())
    assert client.cancelled == ["ft-1"]
    assert run.phase == "cancelled"


def test_cancel_abandons_a_stuck_download(tmp_path):
    client = FakeClient(download_failures=99)
    flow, run, _ = finish(tmp_path, client)
    assert run.phase == "downloading"
    flow.cancel(run)
    assert run.phase == "cancelled" and "download abandoned" in run.error
    assert client.deleted == [
        ("file", "file-1"),
        ("file", "file-2"),
        ("model", "ml-model"),
        ("model", "ml-adapter"),
        ("job", "ft-1"),
    ]
    assert on_disk(tmp_path).in_flight() is None


def test_cancel_with_keep_remote_keeps_the_model_of_a_stuck_download(tmp_path):
    client = FakeClient(download_failures=99)
    flow, run, _ = finish(tmp_path, client)
    flow.cancel(run, keep_remote=True)
    assert run.phase == "cancelled"
    assert client.deleted == [("file", "file-1"), ("file", "file-2")]
    assert run.remote["kept_reason"] == "--keep-remote"
