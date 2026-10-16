"""Scripted stand-in for together_client.FineTuneClient. No network.

`statuses` are returned by job() in order, the last one repeating. The
special statuses "interrupt" (raises KeyboardInterrupt) and "unreachable"
(raises RemoteUnavailable) are consumed once each. `interrupt_launch` creates
the job, then raises KeyboardInterrupt before its id is returned (once)."""

from __future__ import annotations

from pathlib import Path

from personalised_agents.together_client import (
    JobEvent,
    JobState,
    LaunchRejected,
    RemoteUnavailable,
    UploadRejected,
)

ADAPTER = ("adapter_config.json", "adapter_model.safetensors")


class FakeClient:
    def __init__(
        self,
        *,
        statuses=("queued", "running", "completed"),
        events=(),
        reject_upload=None,
        server_reject=None,
        interrupt_wait=False,
        adapter_files=ADAPTER,
        adapter_subdir=None,
        download_failures=0,
        delete_failures=None,
        model_ids=("ml-model", "ml-adapter"),
        reject_launch=None,
        interrupt_launch=False,
    ):
        self.statuses = list(statuses)
        self.event_list = [JobEvent(type=kind, message=message) for kind, message in events]
        self.reject_upload = reject_upload
        self.server_reject = server_reject
        self.interrupt_wait = interrupt_wait
        self.adapter_files = adapter_files
        self.adapter_subdir = adapter_subdir
        self.download_failures = download_failures
        self.delete_failures = dict(delete_failures or {})
        self.model_ids = model_ids
        self.reject_launch = reject_launch
        self.interrupt_launch = interrupt_launch
        self.jobs: dict[str, str] = {}  # job id -> training file id
        self.uploads: list[str] = []
        self.deleted: list[tuple[str, str]] = []
        self.cancelled: list[str] = []
        self.job_kwargs: dict | None = None
        self.jobs_created = 0

    def upload(self, path):
        name = Path(path).name
        if name == self.reject_upload:
            raise UploadRejected(f"{name}: invalid format")
        file_id = f"file-{len(self.uploads) + 1}"
        self.uploads.append(file_id)
        return file_id

    def wait_until_processed(self, file_id):
        if self.interrupt_wait:
            raise KeyboardInterrupt
        if file_id == self.server_reject:
            raise UploadRejected("INVALID_FORMAT", file_id=file_id)

    def create_job(self, **kwargs):
        if self.reject_launch:
            raise LaunchRejected(self.reject_launch)
        self.jobs_created += 1
        self.job_kwargs = kwargs
        job_id = f"ft-{self.jobs_created}"
        self.jobs[job_id] = kwargs["training_file"]
        if self.interrupt_launch:
            self.interrupt_launch = False
            raise KeyboardInterrupt
        return job_id

    def find_jobs(self, training_file):
        return [job_id for job_id, file_id in self.jobs.items() if file_id == training_file]

    def job(self, job_id):
        status = self.statuses.pop(0) if len(self.statuses) > 1 else self.statuses[0]
        if status == "interrupt":
            raise KeyboardInterrupt
        if status == "unreachable":
            raise RemoteUnavailable("connection refused")
        if status == "completed":
            model_id, adapter_id = self.model_ids
            return JobState(status=status, model_object_id=model_id, adapter_object_id=adapter_id)
        return JobState(status=status)

    def events(self, job_id):
        return list(self.event_list)

    def cancel(self, job_id):
        self.cancelled.append(job_id)
        self.statuses = ["cancel_requested", "cancelled"]

    def download_adapter(self, job_id, dest):
        if self.download_failures:
            self.download_failures -= 1
            raise RuntimeError("connection reset during download")
        target = Path(dest) / self.adapter_subdir if self.adapter_subdir else Path(dest)
        target.mkdir(parents=True, exist_ok=True)
        for name in self.adapter_files:
            (target / name).write_text("{}")

    def delete_file(self, file_id):
        self._delete("file", file_id)

    def delete_model(self, model_object_id):
        self._delete("model", model_object_id)

    def delete_job(self, job_id):
        self._delete("job", job_id)

    def _delete(self, kind, remote_id):
        if self.delete_failures.get(remote_id, 0) > 0:
            self.delete_failures[remote_id] -= 1
            raise RuntimeError("409 conflict")
        self.deleted.append((kind, remote_id))
