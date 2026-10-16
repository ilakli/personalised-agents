"""One narrow seam to Together AI's fine-tuning API: upload, launch, poll,
download, delete.

Everything else in the train stage is pure and tested against a fake; only
TogetherFineTuneClient touches the network, and no test constructs it with a
real SDK. Written against the together v2 SDK (2.40): keyword arguments only,
unused arguments omitted rather than passed as None.
"""

from __future__ import annotations

import io
import shutil
import tarfile
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Protocol

from personalised_agents.config import require_env

ATTEMPTS = 3
MAX_FILE_POLLS = 120
ZSTD_MAGIC = b"\x28\xb5\x2f\xfd"


class UploadRejected(RuntimeError):
    """Together refused a file. `file_id` is set when the file reached
    Together (a server-side rejection), so the caller can delete it."""

    def __init__(self, reason: str, file_id: str | None = None) -> None:
        super().__init__(reason)
        self.file_id = file_id


class RemoteUnavailable(RuntimeError):
    """Together could not be reached after retries."""


class LaunchRejected(RuntimeError):
    """Together refused to create the job, so nothing was launched or billed."""


@dataclass(frozen=True)
class JobState:
    status: str
    model_object_id: str | None = None
    adapter_object_id: str | None = None


@dataclass(frozen=True)
class JobEvent:
    type: str
    message: str
    level: str | None = None
    step: int | None = None


class FineTuneClient(Protocol):
    def upload(self, path: Path) -> str: ...

    def wait_until_processed(self, file_id: str) -> None: ...

    def create_job(
        self,
        *,
        training_file: str,
        validation_file: str | None,
        model: str,
        n_epochs: int,
        learning_rate: float,
        lora_r: int,
        lora_alpha: int,
        n_evals: int,
        suffix: str,
    ) -> str: ...

    def find_jobs(self, training_file: str) -> list[str]: ...

    def job(self, job_id: str) -> JobState: ...

    def events(self, job_id: str) -> list[JobEvent]: ...

    def cancel(self, job_id: str) -> None: ...

    def download_adapter(self, job_id: str, dest: Path) -> None: ...

    def delete_file(self, file_id: str) -> None: ...

    def delete_model(self, model_object_id: str) -> None: ...

    def delete_job(self, job_id: str) -> None: ...


def extract_archive(archive: Path, dest: Path) -> None:
    """Unpack a .tar.zst (or plain tar) into dest. The 'data' filter refuses
    members that would land outside dest, links that escape it, and device
    files. dest appears only once extraction fully succeeds."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    raw = Path(archive).read_bytes()
    if raw[:4] == ZSTD_MAGIC:
        import zstandard

        with zstandard.ZstdDecompressor().stream_reader(
            io.BytesIO(raw), read_across_frames=True
        ) as reader:
            raw = reader.read()
    staging = Path(tempfile.mkdtemp(dir=dest.parent, prefix=".extract-"))
    try:
        with tarfile.open(fileobj=io.BytesIO(raw)) as tar:
            tar.extractall(staging, filter="data")
        staging.rename(dest)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise


class TogetherFineTuneClient:
    def __init__(
        self,
        sdk: Any | None = None,
        *,
        poll_seconds: float = 5,
        sleep: Callable[[float], None] = time.sleep,
        transient: tuple[type[BaseException], ...] | None = None,
        not_found: tuple[type[BaseException], ...] | None = None,
        rejected: tuple[type[BaseException], ...] | None = None,
        launch_rejected: tuple[type[BaseException], ...] | None = None,
    ) -> None:
        if sdk is None:
            require_env("TOGETHER_API_KEY")
            import together

            # The SDK's own retries would re-send a timed-out POST: for
            # fine_tuning.create, a second billed job. _call retries instead.
            sdk = together.Together(max_retries=0)
            transient = transient or (
                together.APIConnectionError,
                together.APITimeoutError,
                together.RateLimitError,
                together.InternalServerError,
            )
            not_found = not_found or (together.NotFoundError,)
            rejected = rejected or (together.FileTypeError,)
            # Definite refusals: create checks settings client-side (ValueError)
            # and the API answers 4xx before any job exists.
            launch_rejected = launch_rejected or (
                ValueError,
                together.BadRequestError,
                together.UnprocessableEntityError,
                together.NotFoundError,
                together.PermissionDeniedError,
                together.AuthenticationError,
            )
        self._sdk = sdk
        self._poll_seconds = poll_seconds
        self._sleep = sleep
        self._transient = transient or ()
        self._not_found = not_found or ()
        self._rejected = rejected or ()
        self._launch_rejected = launch_rejected or ()

    def _call(self, fn: Callable[[], Any], *, retry: bool = True) -> Any:
        attempts = ATTEMPTS if retry else 1
        for attempt in range(1, attempts + 1):
            try:
                return fn()
            except self._transient as error:
                if attempt == attempts:
                    raise RemoteUnavailable(f"Together unreachable ({error})") from error
                self._sleep(2**attempt)
        raise AssertionError("unreachable")

    def upload(self, path: Path) -> str:
        try:
            response = self._call(
                lambda: self._sdk.files.upload(file=Path(path), purpose="fine-tune", check=True)
            )
        except self._rejected as error:
            raise UploadRejected(str(error)) from error
        return response.id

    def wait_until_processed(self, file_id: str) -> None:
        for _ in range(MAX_FILE_POLLS):
            info = self._call(lambda: self._sdk.files.retrieve(file_id))
            status = getattr(info, "processing_status", None)
            if status == "COMPLETED" or (status is None and getattr(info, "processed", False)):
                return
            if status in ("FAILED", "INVALID_FORMAT"):
                report = getattr(info, "validation_report", None)
                reason = f"{status}: {report}" if report else status
                raise UploadRejected(reason, file_id=file_id)
            self._sleep(self._poll_seconds)
        raise RemoteUnavailable(f"file {file_id} still processing after {MAX_FILE_POLLS} checks")

    def create_job(
        self,
        *,
        training_file: str,
        validation_file: str | None,
        model: str,
        n_epochs: int,
        learning_rate: float,
        lora_r: int,
        lora_alpha: int,
        n_evals: int,
        suffix: str,
    ) -> str:
        kwargs: dict[str, Any] = {
            "training_file": training_file,
            "model": model,
            "n_epochs": n_epochs,
            "learning_rate": learning_rate,
            "lora": True,
            "lora_r": lora_r,
            "lora_alpha": lora_alpha,
            "suffix": suffix,
        }
        if validation_file:
            kwargs["validation_file"] = validation_file
            kwargs["n_evals"] = n_evals
        # Never retried: a retry after a timeout could launch a second job.
        try:
            response = self._call(lambda: self._sdk.fine_tuning.create(**kwargs), retry=False)
        except self._launch_rejected as error:
            raise LaunchRejected(str(error)) from error
        return response.id

    def find_jobs(self, training_file: str) -> list[str]:
        """Ids of the jobs launched on this training file: how an interrupted
        launch is told apart from one that never reached Together."""
        response = self._call(lambda: self._sdk.fine_tuning.list())
        return [job.id for job in response.data if job.training_file == training_file]

    def job(self, job_id: str) -> JobState:
        response = self._call(lambda: self._sdk.fine_tuning.retrieve(job_id))
        return JobState(
            status=response.status,
            model_object_id=getattr(response, "api_model_object_id", None),
            adapter_object_id=getattr(response, "adapter_object_id", None),
        )

    def events(self, job_id: str) -> list[JobEvent]:
        response = self._call(lambda: self._sdk.fine_tuning.list_events(job_id))
        return [
            JobEvent(
                type=event.type,
                message=event.message,
                level=getattr(event, "level", None),
                step=getattr(event, "step", None),
            )
            for event in response.data
        ]

    def cancel(self, job_id: str) -> None:
        self._call(lambda: self._sdk.fine_tuning.cancel(job_id))

    def download_adapter(self, job_id: str, dest: Path) -> None:
        dest = Path(dest)
        if dest.exists():
            shutil.rmtree(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        archive = dest.parent / "adapter.tar.zst"
        response = self._call(
            lambda: self._sdk.fine_tuning.content(ft_id=job_id, checkpoint="adapter")
        )
        response.write_to_file(archive)
        extract_archive(archive, dest)  # on failure the archive stays for inspection
        archive.unlink()

    def _delete(self, fn: Callable[[], Any]) -> None:
        try:
            self._call(fn)
        except self._not_found:
            pass  # already gone: deletion is idempotent

    def delete_file(self, file_id: str) -> None:
        self._delete(lambda: self._sdk.files.delete(file_id))

    def delete_model(self, model_object_id: str) -> None:
        self._delete(lambda: self._sdk.beta.models.delete(model_object_id))

    def delete_job(self, job_id: str) -> None:
        self._delete(lambda: self._sdk.fine_tuning.delete(job_id))
