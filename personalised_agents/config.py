"""Configuration loading. Knobs come from config.yaml; secrets come from the
environment, never from disk."""

from __future__ import annotations

import os
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml


class MissingSecretError(RuntimeError):
    """Raised when a required secret environment variable is unset."""


@dataclass(frozen=True)
class ExtractConfig:
    session_gap_minutes: int = 30
    max_dwell_seconds: int = 1800
    default_dwell_seconds: int = 60
    browsers: tuple[str, ...] = ("auto",)
    output_path: str = "data/history.jsonl"


@dataclass(frozen=True)
class Config:
    extract: ExtractConfig = field(default_factory=ExtractConfig)
    raw: dict[str, Any] = field(default_factory=dict)


def _build_extract(section: dict[str, Any]) -> ExtractConfig:
    known = {f.name for f in fields(ExtractConfig)}
    kwargs = {key: value for key, value in section.items() if key in known}
    if "browsers" in kwargs:
        kwargs["browsers"] = tuple(kwargs["browsers"])
    return ExtractConfig(**kwargs)


def load_config(path: str | Path = "config.yaml") -> Config:
    path = Path(path)
    raw: dict[str, Any] = {}
    if path.exists():
        raw = yaml.safe_load(path.read_text()) or {}
    return Config(extract=_build_extract(raw.get("extract") or {}), raw=raw)


def require_env(name: str) -> str:
    value = os.environ.get(name, "")
    if not value.strip():
        raise MissingSecretError(
            f"{name} is not set. Export it in your shell; "
            "secrets are never read from config.yaml."
        )
    return value
