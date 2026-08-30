"""Browsers hold their history databases open and locked. Always read a copy."""

from __future__ import annotations

import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

SIDECAR_SUFFIXES = ("-wal", "-shm", "-journal")


@contextmanager
def copied_database(path: str | Path) -> Iterator[Path]:
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"no history database at {source}")

    with tempfile.TemporaryDirectory(prefix="personalised-agents-") as tmpdir:
        destination = Path(tmpdir) / source.name
        shutil.copy2(source, destination)
        for suffix in SIDECAR_SUFFIXES:
            sidecar = source.with_name(source.name + suffix)
            if sidecar.exists():
                shutil.copy2(sidecar, destination.with_name(destination.name + suffix))
        yield destination
