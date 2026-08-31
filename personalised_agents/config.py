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
class EnrichConfig:
    top_pages: int = 1500
    fetch_delay_seconds: float = 0.2
    recent_days: int = 60
    clusters: int = 12
    min_trend_visits: int = 5
    page_text_limit: int = 6000
    summary_model: str = "claude-haiku-4-5"
    label_model: str = "claude-opus-5"
    batch_poll_seconds: int = 30
    blocklist_extra: tuple[str, ...] = ()
    decisions_path: str = "data/decisions.jsonl"
    review_dir: str = "data/review"
    corpus_dir: str = "data/corpus"


@dataclass(frozen=True)
class Config:
    extract: ExtractConfig = field(default_factory=ExtractConfig)
    enrich: EnrichConfig = field(default_factory=EnrichConfig)
    raw: dict[str, Any] = field(default_factory=dict)


def _build_section(cls, section: dict[str, Any], tuple_fields: tuple[str, ...] = ()):
    known = {f.name for f in fields(cls)}
    kwargs = {key: value for key, value in section.items() if key in known}
    for name in tuple_fields:
        if name in kwargs:
            kwargs[name] = tuple(kwargs[name])
    return cls(**kwargs)


def _build_extract(section: dict[str, Any]) -> ExtractConfig:
    return _build_section(ExtractConfig, section, ("browsers",))


def _build_enrich(section: dict[str, Any]) -> EnrichConfig:
    return _build_section(EnrichConfig, section, ("blocklist_extra",))


def load_config(path: str | Path = "config.yaml") -> Config:
    path = Path(path)
    raw: dict[str, Any] = {}
    if path.exists():
        raw = yaml.safe_load(path.read_text()) or {}
    return Config(
        extract=_build_extract(raw.get("extract") or {}),
        enrich=_build_enrich(raw.get("enrich") or {}),
        raw=raw,
    )


def require_env(name: str) -> str:
    value = os.environ.get(name, "")
    if not value.strip():
        raise MissingSecretError(
            f"{name} is not set. Export it in your shell; "
            "secrets are never read from config.yaml."
        )
    return value
