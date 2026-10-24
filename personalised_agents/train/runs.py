"""The run record (data/models.json), run identity, and the train lock.

models.json is the only memory of what exists on Together, so it is
rewritten atomically after every state change and never overwritten when it
cannot be read."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Iterable

from personalised_agents.config import TrainConfig
from personalised_agents.curate.store import canonical_json

NON_TERMINAL = ("uploading", "training", "downloading", "cleaning")
TERMINAL = ("done", "failed", "cancelled")
IDENTITY_SETTINGS = (
    "epochs",
    "learning_rate",
    "lora_r",
    "lora_alpha",
    "validation_fraction",
    "n_evals",
)


class RegistryError(RuntimeError):
    """models.json exists but cannot be read."""


class LockHeld(RuntimeError):
    def __init__(self, pid: int, process: str = "train") -> None:
        super().__init__(f"another {process} process (pid {pid}) is running; wait for it to finish")
        self.pid = pid


def _remote_default() -> dict:
    return {"pending_deletions": [], "kept_reason": None}


@dataclass
class Run:
    run_id: str
    identity: str
    created_at: str
    base_model: str
    hyperparams: dict
    dataset: dict
    estimate: dict
    phase: str = "uploading"
    job_status: str | None = None
    job_id: str | None = None
    training_file_id: str | None = None
    validation_file_id: str | None = None
    model_object_id: str | None = None
    adapter_object_id: str | None = None
    adapter_path: str | None = None
    adapter_verified: bool = False
    adapter_files: list[str] = field(default_factory=list)
    keep_remote: bool = False
    events_seen: int = 0
    remote: dict = field(default_factory=_remote_default)
    error: str | None = None

    @classmethod
    def from_dict(cls, data: dict) -> "Run":
        known = set(cls.__dataclass_fields__)
        return cls(**{key: value for key, value in data.items() if key in known})


@dataclass
class Registry:
    current: str | None = None
    runs: list[Run] = field(default_factory=list)

    def in_flight(self) -> Run | None:
        return next((run for run in self.runs if run.phase in NON_TERMINAL), None)

    def done_with_identity(self, identity: str) -> Run | None:
        return next(
            (run for run in reversed(self.runs) if run.identity == identity and run.phase == "done"),
            None,
        )


def hyperparams(config: TrainConfig) -> dict:
    return {name: getattr(config, name) for name in IDENTITY_SETTINGS}


def run_identity(dataset_sha256: str, config: TrainConfig) -> str:
    # canonical_json rejects floats, so numeric settings travel as repr strings.
    payload = {"dataset_sha256": dataset_sha256, "base_model": config.base_model}
    payload.update({name: repr(getattr(config, name)) for name in IDENTITY_SETTINGS})
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


def new_run_id(identity: str, now: datetime, taken: Iterable[str] = ()) -> str:
    base = f"{now.strftime('%Y%m%d-%H%M%S')}-{identity[:6]}"
    taken = set(taken)
    run_id, suffix = base, 2
    while run_id in taken:
        run_id = f"{base}-{suffix}"
        suffix += 1
    return run_id


def load_registry(path: str | Path) -> Registry:
    path = Path(path)
    if not path.exists():
        return Registry()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return Registry(
            current=data.get("current"),
            runs=[Run.from_dict(run) for run in data.get("runs", [])],
        )
    except (json.JSONDecodeError, TypeError, AttributeError) as error:
        raise RegistryError(
            f"{path} is unreadable ({error}). It records what exists on Together, so "
            "train will not overwrite it; fix or move it, then re-run."
        ) from error


def save_registry(registry: Registry, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    payload = {"current": registry.current, "runs": [asdict(run) for run in registry.runs]}
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _read_pid(path: Path) -> int | None:
    try:
        return int(path.read_text().strip())
    except (OSError, ValueError):
        return None


def _alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


class TrainLock:
    """One process at a time per lock file: a double train launch would
    upload the data twice and pay Together's minimum twice; a double
    evaluate would generate and judge everything twice."""

    def __init__(self, path: str | Path, process: str = "train") -> None:
        self.path = Path(path)
        self.process = process
        self.stale_cleared = False

    def __enter__(self) -> "TrainLock":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        for _ in range(2):
            try:
                fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                pid = _read_pid(self.path)
                if pid is not None and _alive(pid):
                    raise LockHeld(pid, self.process)
                self.path.unlink(missing_ok=True)
                self.stale_cleared = True
                continue
            with os.fdopen(fd, "w") as handle:
                handle.write(str(os.getpid()))
            return self
        raise LockHeld(_read_pid(self.path) or -1, self.process)

    def __exit__(self, *exc_info) -> None:
        self.path.unlink(missing_ok=True)
