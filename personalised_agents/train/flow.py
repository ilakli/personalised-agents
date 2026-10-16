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
from personalised_agents.together_client import FineTuneClient, UploadRejected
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
        run.phase = "training"
        self.save()
        self.out(f"Launched job {run.job_id} (run {run.run_id}).")
        return run

    def abandon_upload(self, run: Run) -> None:
        self.out(f"Run {run.run_id} was interrupted before launch; deleting its partial uploads.")
        self._end(run, "failed", "interrupted before launch")

    # -- ending and deleting -------------------------------------------------

    def _end(self, run: Run, phase: str, message: str) -> None:
        run.phase = phase
        run.error = message
        self._schedule(run, self._file_deletions(run))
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
