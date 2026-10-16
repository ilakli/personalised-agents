import io
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest
import zstandard

from personalised_agents.config import MissingSecretError
from personalised_agents.together_client import (
    JobEvent,
    JobState,
    LaunchRejected,
    RemoteUnavailable,
    TogetherFineTuneClient,
    UploadRejected,
    extract_archive,
)


class Transient(Exception):
    pass


class NotFound(Exception):
    pass


class Rejected(Exception):
    pass


class Refused(Exception):
    pass


class FakeSDK:
    """The slice of the together v2 SDK the client uses. Records every call;
    `raise_on[name]` holds exceptions to raise, in order, before succeeding."""

    def __init__(self):
        self.calls = []
        self.raise_on = {}
        self.file_statuses = ["COMPLETED"]
        self.validation_report = None
        self.archive = b""
        self.files = SimpleNamespace(
            upload=self._upload,
            retrieve=self._retrieve_file,
            delete=lambda id: self._record("files.delete", id),
        )
        self.fine_tuning = SimpleNamespace(
            create=self._create,
            retrieve=self._retrieve_job,
            list_events=self._list_events,
            list=self._list_jobs,
            cancel=lambda id: self._record("fine_tuning.cancel", id),
            delete=lambda id: self._record("fine_tuning.delete", id),
            content=self._content,
        )
        self.beta = SimpleNamespace(
            models=SimpleNamespace(delete=lambda id: self._record("beta.models.delete", id))
        )

    def _record(self, name, *args, **kwargs):
        self.calls.append((name, args, kwargs))
        errors = self.raise_on.get(name)
        if errors:
            raise errors.pop(0)

    def _upload(self, **kwargs):
        self._record("files.upload", **kwargs)
        return SimpleNamespace(id="file-1")

    def _retrieve_file(self, id):
        self._record("files.retrieve", id)
        status = self.file_statuses.pop(0) if len(self.file_statuses) > 1 else self.file_statuses[0]
        return SimpleNamespace(
            id=id,
            processing_status=status,
            processed=status == "COMPLETED",
            validation_report=self.validation_report,
        )

    def _create(self, **kwargs):
        self._record("fine_tuning.create", **kwargs)
        return SimpleNamespace(id="ft-1")

    def _retrieve_job(self, id):
        self._record("fine_tuning.retrieve", id)
        return SimpleNamespace(
            id=id, status="completed", api_model_object_id="ml-1", adapter_object_id="ml-2"
        )

    def _list_events(self, id):
        self._record("fine_tuning.list_events", id)
        event = SimpleNamespace(type="job_start", message="Job started", level="info", step=None)
        return SimpleNamespace(data=[event])

    def _list_jobs(self):
        self._record("fine_tuning.list")
        return SimpleNamespace(
            data=[
                SimpleNamespace(id="ft-1", training_file="file-1"),
                SimpleNamespace(id="ft-2", training_file="file-7"),
            ]
        )

    def _content(self, **kwargs):
        self._record("fine_tuning.content", **kwargs)
        archive = self.archive
        return SimpleNamespace(write_to_file=lambda path: Path(path).write_bytes(archive))


def client(sdk):
    return TogetherFineTuneClient(
        sdk,
        sleep=lambda seconds: None,
        transient=(Transient,),
        not_found=(NotFound,),
        rejected=(Rejected,),
        launch_rejected=(Refused,),
    )


def names(sdk):
    return [call[0] for call in sdk.calls]


def tar_zst(members):
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w") as tar:
        for name, data in members.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    out = io.BytesIO()
    with zstandard.ZstdCompressor().stream_writer(out, closefd=False) as writer:
        writer.write(raw.getvalue())
    return out.getvalue()


ADAPTER = {"adapter_config.json": b"{}", "adapter_model.safetensors": b"weights"}
JOB = {
    "training_file": "file-1",
    "validation_file": None,
    "model": "Qwen/Qwen3.5-4B",
    "n_epochs": 3,
    "learning_rate": 0.0001,
    "lora_r": 16,
    "lora_alpha": 32,
    "n_evals": 5,
    "suffix": "personalised-agents",
}


def test_real_client_requires_the_api_key(monkeypatch):
    monkeypatch.delenv("TOGETHER_API_KEY", raising=False)
    with pytest.raises(MissingSecretError):
        TogetherFineTuneClient()


def test_real_client_turns_off_the_sdks_own_retries(monkeypatch):
    # The SDK retries a POST that timed out; for fine_tuning.create that would
    # launch, and bill, a second job. The client's own retries skip create.
    import together

    seen = {}
    monkeypatch.setenv("TOGETHER_API_KEY", "test-key")
    monkeypatch.setattr(together, "Together", lambda **kwargs: seen.update(kwargs) or FakeSDK())
    TogetherFineTuneClient()
    assert seen == {"max_retries": 0}


def test_upload_sends_a_checked_fine_tune_file(tmp_path):
    sdk = FakeSDK()
    path = tmp_path / "train.jsonl"
    path.write_text("{}\n")
    assert client(sdk).upload(path) == "file-1"
    assert sdk.calls[0] == ("files.upload", (), {"file": path, "purpose": "fine-tune", "check": True})


def test_client_side_check_failure_is_an_upload_rejection(tmp_path):
    sdk = FakeSDK()
    sdk.raise_on["files.upload"] = [Rejected("bad roles")]
    with pytest.raises(UploadRejected, match="bad roles") as info:
        client(sdk).upload(tmp_path / "train.jsonl")
    assert info.value.file_id is None


def test_wait_polls_until_completed():
    sdk = FakeSDK()
    sdk.file_statuses = ["PENDING", "RUNNING", "COMPLETED"]
    client(sdk).wait_until_processed("file-1")
    assert names(sdk).count("files.retrieve") == 3


def test_server_rejection_carries_the_file_id_and_report():
    sdk = FakeSDK()
    sdk.file_statuses = ["INVALID_FORMAT"]
    sdk.validation_report = "line 3: bad role"
    with pytest.raises(UploadRejected, match="line 3: bad role") as info:
        client(sdk).wait_until_processed("file-9")
    assert info.value.file_id == "file-9"


def test_transient_errors_are_retried():
    sdk = FakeSDK()
    sdk.raise_on["fine_tuning.retrieve"] = [Transient("blip"), Transient("blip")]
    state = client(sdk).job("ft-1")
    assert state == JobState(status="completed", model_object_id="ml-1", adapter_object_id="ml-2")
    assert names(sdk).count("fine_tuning.retrieve") == 3


def test_persistent_transient_errors_become_remote_unavailable():
    sdk = FakeSDK()
    sdk.raise_on["fine_tuning.retrieve"] = [Transient("down")] * 3
    with pytest.raises(RemoteUnavailable):
        client(sdk).job("ft-1")


def test_create_job_sends_lora_settings_and_validation():
    sdk = FakeSDK()
    job_id = client(sdk).create_job(
        training_file="file-1",
        validation_file="file-2",
        model="Qwen/Qwen3.5-4B",
        n_epochs=3,
        learning_rate=0.0001,
        lora_r=16,
        lora_alpha=32,
        n_evals=5,
        suffix="personalised-agents",
    )
    assert job_id == "ft-1"
    assert sdk.calls[0][2] == {
        "training_file": "file-1",
        "validation_file": "file-2",
        "n_evals": 5,
        "model": "Qwen/Qwen3.5-4B",
        "n_epochs": 3,
        "learning_rate": 0.0001,
        "lora": True,
        "lora_r": 16,
        "lora_alpha": 32,
        "suffix": "personalised-agents",
    }


def test_create_job_without_validation_omits_both_keys():
    sdk = FakeSDK()
    client(sdk).create_job(
        training_file="file-1",
        validation_file=None,
        model="Qwen/Qwen3.5-4B",
        n_epochs=3,
        learning_rate=0.0001,
        lora_r=16,
        lora_alpha=32,
        n_evals=5,
        suffix="personalised-agents",
    )
    kwargs = sdk.calls[0][2]
    assert "validation_file" not in kwargs and "n_evals" not in kwargs


def test_create_job_is_never_retried():
    sdk = FakeSDK()
    sdk.raise_on["fine_tuning.create"] = [Transient("timeout")]
    with pytest.raises(RemoteUnavailable):
        client(sdk).create_job(
            training_file="file-1",
            validation_file=None,
            model="m",
            n_epochs=1,
            learning_rate=0.0001,
            lora_r=16,
            lora_alpha=32,
            n_evals=0,
            suffix="personalised-agents",
        )
    assert names(sdk).count("fine_tuning.create") == 1


def test_a_refused_launch_is_a_launch_rejection():
    sdk = FakeSDK()
    sdk.raise_on["fine_tuning.create"] = [Refused("lora_r exceeds the model's maximum")]
    with pytest.raises(LaunchRejected, match="maximum"):
        client(sdk).create_job(**JOB)


def test_find_jobs_matches_the_training_file():
    assert client(FakeSDK()).find_jobs("file-1") == ["ft-1"]


def test_events_are_mapped():
    sdk = FakeSDK()
    assert client(sdk).events("ft-1") == [
        JobEvent(type="job_start", message="Job started", level="info", step=None)
    ]


def test_cancel_calls_the_job_endpoint():
    sdk = FakeSDK()
    client(sdk).cancel("ft-1")
    assert sdk.calls[0] == ("fine_tuning.cancel", ("ft-1",), {})


def test_deletes_target_the_right_endpoints():
    sdk = FakeSDK()
    c = client(sdk)
    c.delete_file("file-1")
    c.delete_model("ml-1")
    c.delete_job("ft-1")
    assert names(sdk) == ["files.delete", "beta.models.delete", "fine_tuning.delete"]


def test_deleting_something_already_gone_succeeds():
    sdk = FakeSDK()
    sdk.raise_on["files.delete"] = [NotFound("gone")]
    client(sdk).delete_file("file-1")


def test_download_extracts_the_adapter(tmp_path):
    sdk = FakeSDK()
    sdk.archive = tar_zst(ADAPTER)
    dest = tmp_path / "run" / "adapter"
    client(sdk).download_adapter("ft-1", dest)
    assert sorted(p.name for p in dest.iterdir()) == sorted(ADAPTER)
    assert not (tmp_path / "run" / "adapter.tar.zst").exists()
    content_call = next(call for call in sdk.calls if call[0] == "fine_tuning.content")
    assert content_call[2] == {"ft_id": "ft-1", "checkpoint": "adapter"}


def test_download_replaces_leftovers_from_an_earlier_attempt(tmp_path):
    dest = tmp_path / "run" / "adapter"
    dest.mkdir(parents=True)
    (dest / "partial.bin").write_text("junk")
    sdk = FakeSDK()
    sdk.archive = tar_zst(ADAPTER)
    client(sdk).download_adapter("ft-1", dest)
    assert not (dest / "partial.bin").exists()
    assert (dest / "adapter_config.json").exists()


def test_unreadable_archive_is_kept_for_inspection(tmp_path):
    sdk = FakeSDK()
    sdk.archive = b"not an archive"
    dest = tmp_path / "run" / "adapter"
    with pytest.raises(tarfile.ReadError):
        client(sdk).download_adapter("ft-1", dest)
    assert (tmp_path / "run" / "adapter.tar.zst").exists()
    assert not dest.exists()


def test_extraction_refuses_paths_outside_dest(tmp_path):
    archive = tmp_path / "evil.tar.zst"
    archive.write_bytes(tar_zst({"../evil.txt": b"x"}))
    with pytest.raises(tarfile.FilterError):
        extract_archive(archive, tmp_path / "out")
    assert not (tmp_path / "evil.txt").exists()
    assert not (tmp_path / "out").exists()
