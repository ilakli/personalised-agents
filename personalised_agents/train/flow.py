"""The train phase machine.

Every state change is saved to models.json before the next remote call, so
an interruption at any point — Ctrl-C, a crash, a closed laptop — leaves a
record the next invocation resumes from. Phases: uploading → training →
downloading → cleaning → done, or failed / cancelled.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from personalised_agents.config import TrainConfig
from personalised_agents.together_client import FineTuneClient, LaunchRejected, UploadRejected
from personalised_agents.train.dataset import Dataset, Estimate, write_rows
from personalised_agents.train.runs import (
    TERMINAL,
    Registry,
    Run,
    hyperparams,
    new_run_id,
    run_identity,
    save_registry,
)

# Appears in the Together model name; never derived from user data.
SUFFIX = "personalised-agents"

ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")
LAST_EVENTS_ON_ERROR = 5


def find_adapter(root: Path) -> Path | None:
    """The directory holding the PEFT adapter files: root itself or one level
    below it (Together's archive layout is undocumented)."""
    if not root.is_dir():
        return None
    for directory in [root, *sorted(p for p in root.iterdir() if p.is_dir())]:
        if all((directory / name).is_file() for name in ADAPTER_FILES):
            return directory
    return None


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


@dataclass
class Flow:
    client: FineTuneClient
    config: TrainConfig
    registry: Registry
    registry_path: Path
    models_dir: Path
    out: Callable[[str], None] = print
    sleep: Callable[[float], None] = time.sleep
    now: Callable[[], datetime] = _utc_now

    def save(self) -> None:
        save_registry(self.registry, self.registry_path)

    # -- launching ---------------------------------------------------------

    def start_run(
        self,
        dataset: Dataset,
        train_rows: list[dict],
        validation_rows: list[dict],
        estimate: Estimate,
        *,
        keep_remote: bool,
    ) -> Run:
        identity = run_identity(dataset.sha256, self.config)
        created = self.now()
        run = Run(
            run_id=new_run_id(identity, created, (r.run_id for r in self.registry.runs)),
            identity=identity,
            created_at=created.strftime("%Y-%m-%dT%H:%M:%SZ"),
            base_model=self.config.base_model,
            hyperparams=hyperparams(self.config),
            dataset={
                "sha256": dataset.sha256,
                "train_rows": len(train_rows),
                "validation_rows": len(validation_rows),
            },
            estimate={"tokens": estimate.billed_tokens, "usd": estimate.usd},
            keep_remote=keep_remote,
        )
        self.registry.runs.append(run)
        self.save()

        run_dir = self.models_dir / run.run_id
        write_rows(train_rows, run_dir / "train.jsonl")
        if validation_rows:
            write_rows(validation_rows, run_dir / "validation.jsonl")
        try:
            self.out("Uploading the training file to Together ...")
            run.training_file_id = self.client.upload(run_dir / "train.jsonl")
            self.save()
            self.client.wait_until_processed(run.training_file_id)
            if validation_rows:
                self.out("Uploading the validation file ...")
                run.validation_file_id = self.client.upload(run_dir / "validation.jsonl")
                self.save()
                self.client.wait_until_processed(run.validation_file_id)
        except UploadRejected as rejected:
            self._end(run, "failed", f"Together rejected the upload: {rejected}")
            return run

        try:
            run.job_id = self.client.create_job(
                training_file=run.training_file_id,
                validation_file=run.validation_file_id,
                model=self.config.base_model,
                n_epochs=self.config.epochs,
                learning_rate=self.config.learning_rate,
                lora_r=self.config.lora_r,
                lora_alpha=self.config.lora_alpha,
                n_evals=self.config.n_evals,
                suffix=SUFFIX,
            )
        except LaunchRejected as rejected:
            self._end(run, "failed", f"Together refused to launch the job: {rejected}")
            return run
        run.phase = "training"
        self.save()
        self.out(f"Launched job {run.job_id} (run {run.run_id}).")
        return run

    def adopt_launched_job(self, run: Run) -> bool:
        """An interrupted launch may still have reached Together. Look for its
        job before treating the upload as abandoned, so a re-run reattaches
        instead of launching (and billing) a second job."""
        if not run.training_file_id:
            return False
        # Together deduplicates identical uploads, so an earlier run's job can
        # share this file id; never adopt a job another run already records.
        recorded = {other.job_id for other in self.registry.runs if other.job_id}
        jobs = [job for job in self.client.find_jobs(run.training_file_id) if job not in recorded]
        if not jobs:
            return False
        run.job_id = jobs[0]
        run.phase = "training"
        self.save()
        self.out(f"Job {run.job_id} was launched before the interruption; reattaching.")
        return True

    def abandon_upload(self, run: Run) -> None:
        self.out(f"Run {run.run_id} was interrupted before launch; deleting its partial uploads.")
        self._end(run, "failed", "interrupted before launch")

    # -- driving a launched run --------------------------------------------

    def drive(self, run: Run) -> Run:
        """Advance a launched run until it is terminal, or until a failed
        download leaves it at `downloading` for the next invocation."""
        while run.phase in ("training", "downloading", "cleaning"):
            if run.phase == "training":
                self._poll(run)
            elif run.phase == "downloading":
                if not self._download(run):
                    break
            else:
                self._clean(run)
        return run

    def cancel(self, run: Run, *, keep_remote: bool = False) -> Run:
        if run.phase == "uploading" and not self.adopt_launched_job(run):
            self._end(run, "cancelled", "cancelled before launch")
            return run
        if run.phase == "training":
            self.client.cancel(run.job_id)
            self.out(f"Cancellation requested for job {run.job_id}.")
        elif run.phase == "downloading":
            self._abandon_download(run, keep_remote=keep_remote or run.keep_remote)
            return run
        else:
            self.out(f"Run {run.run_id} has finished training; nothing to cancel, finishing it.")
        return self.drive(run)

    def _abandon_download(self, run: Run, *, keep_remote: bool) -> None:
        """The way out of a download that keeps failing. The uploaded files
        went when training completed; the model goes too unless kept."""
        run.phase = "cancelled"
        run.error = f"download abandoned ({run.error})" if run.error else "download abandoned"
        if keep_remote:
            run.remote["kept_reason"] = "--keep-remote"
        else:
            self._schedule(run, self._model_deletions(run))
        self.save()
        self.out(f"Run {run.run_id} cancelled: {run.error}")
        self.retry_deletions(run)

    def _poll(self, run: Run) -> None:
        while True:
            state = self.client.job(run.job_id)
            events = self.client.events(run.job_id)
            for event in events[run.events_seen:]:
                self.out(f"  [{event.type}] {event.message}")
            run.events_seen = len(events)
            if state.status != run.job_status:
                self.out(f"Job {run.job_id}: {state.status}")
            run.job_status = state.status
            run.model_object_id = state.model_object_id or run.model_object_id
            run.adapter_object_id = state.adapter_object_id or run.adapter_object_id
            if state.status == "completed":
                # Training is over: the uploaded files are no longer needed,
                # even if the download then keeps failing.
                run.phase = "downloading"
                self._schedule(run, self._file_deletions(run))
                self.save()
                self.retry_deletions(run)
                return
            if state.status == "cancelled":
                self._end(run, "cancelled", "cancelled on Together")
                return
            if state.status == "error":
                detail = "; ".join(e.message for e in events[-LAST_EVENTS_ON_ERROR:])
                self._end(run, "failed", f"Together reported an error: {detail or 'no details'}")
                return
            self.save()
            self.sleep(self.config.poll_seconds)

    def _download(self, run: Run) -> bool:
        dest = self.models_dir / run.run_id / "adapter"
        self.out(f"Downloading the adapter to {dest} ...")
        try:
            self.client.download_adapter(run.job_id, dest)
        except Exception as error:  # noqa: BLE001 — any failure must leave the run resumable
            run.error = f"download failed: {error}"
            self.save()
            self.out(f"Download failed ({error}). The model stays on Together; re-run `train` to retry.")
            return False
        run.error = None
        deletions: list[dict] = []
        found = find_adapter(dest)
        if found is not None:
            run.adapter_path = str(found)
            run.adapter_files = sorted(p.name for p in found.iterdir())
            run.adapter_verified = True
            self.registry.current = run.run_id
            self.out(f"Adapter verified: {found}")
            if run.keep_remote:
                run.remote["kept_reason"] = "--keep-remote"
            else:
                deletions += self._model_deletions(run)
        else:
            listing = sorted(str(p.relative_to(dest)) for p in dest.rglob("*"))[:20]
            run.adapter_path = str(dest)
            run.adapter_files = listing
            run.remote["kept_reason"] = f"unexpected adapter layout: {listing}"
            self.out(
                f"WARNING: expected {' and '.join(ADAPTER_FILES)} in {dest}, found {listing}. "
                "The trained model stays on Together so nothing is lost; `current` is unchanged."
            )
        self._schedule(run, deletions)
        run.phase = "cleaning"
        self.save()
        return True

    def _model_deletions(self, run: Run) -> list[dict]:
        items: list[dict] = []
        for model_id in (run.model_object_id, run.adapter_object_id):
            item = {"kind": "model", "id": model_id}
            if model_id and item not in items:
                items.append(item)
        if run.job_id:
            items.append({"kind": "job", "id": run.job_id})
        return items

    def _clean(self, run: Run) -> None:
        remaining = self.retry_deletions(run)
        run.phase = "done"
        self.save()
        if remaining:
            self.out(
                f"{len(remaining)} object(s) are still on Together; "
                "`train` and `train --status` will retry deleting them."
            )
        elif run.remote["kept_reason"]:
            self.out(
                "Uploaded files deleted. The trained model stays on Together "
                f"({run.remote['kept_reason']})."
            )
        else:
            self.out("Uploaded files, the trained model and the job record are deleted from Together.")

    # -- ending and deleting -------------------------------------------------

    def _end(self, run: Run, phase: str, message: str) -> None:
        """Fail or cancel a run before it completed: delete the uploaded files,
        and the job record (and any model it made) if it got that far."""
        run.phase = phase
        run.error = message
        self._schedule(run, self._file_deletions(run) + self._model_deletions(run))
        self.save()
        self.out(f"Run {run.run_id} {phase}: {message}")
        self.retry_deletions(run)

    def _file_deletions(self, run: Run) -> list[dict]:
        file_ids = (run.training_file_id, run.validation_file_id)
        return [{"kind": "file", "id": file_id} for file_id in file_ids if file_id]

    def _schedule(self, run: Run, items: list[dict]) -> None:
        pending = run.remote["pending_deletions"]
        for item in items:
            if item not in pending:
                pending.append(item)

    def retry_deletions(self, run: Run) -> list[dict]:
        pending = run.remote["pending_deletions"]
        for item in list(pending):
            try:
                self._delete(item)
            except Exception as error:  # noqa: BLE001 — a failed delete is recorded, never fatal
                self.out(
                    f"Could not delete {item['kind']} {item['id']} from Together ({error}); "
                    "will retry on the next `train` or `train --status`."
                )
                continue
            pending.remove(item)
            self.save()
        return list(pending)

    def retry_all_pending(self) -> int:
        remaining = 0
        for run in self.registry.runs:
            if run.phase in TERMINAL and run.remote["pending_deletions"]:
                remaining += len(self.retry_deletions(run))
        return remaining

    def _delete(self, item: dict) -> None:
        kind, remote_id = item["kind"], item["id"]
        if kind == "file":
            self.client.delete_file(remote_id)
        elif kind == "model":
            self.client.delete_model(remote_id)
        elif kind == "job":
            self.client.delete_job(remote_id)
        else:
            raise ValueError(f"unknown remote object kind: {kind}")
