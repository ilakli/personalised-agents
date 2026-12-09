"""Configuration loading. Knobs come from config.yaml; secrets come from the
environment, never from disk."""

from __future__ import annotations

import os
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, MutableMapping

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
class CaptureConfig:
    port: int = 18423
    captures_dir: str = "data/captures"
    token_path: str = "data/capture_token"


@dataclass(frozen=True)
class EnrichConfig:
    top_pages: int = 1500
    fetch_delay_seconds: float = 0.2
    recent_days: int = 60
    clusters: int = 12
    min_trend_visits: int = 5
    page_text_limit: int = 6000
    summary_model: str = "claude-haiku-5-5"
    label_model: str = "claude-opus-5"
    intent_model: str = "claude-sonnet-5"
    batch_poll_seconds: int = 30
    blocklist_extra: tuple[str, ...] = ()
    trails_only_domains: tuple[str, ...] = ()
    captures_dir: str = "data/captures"
    browser_profile_dir: str = "data/browser_profile"
    decisions_path: str = "data/decisions.jsonl"
    review_dir: str = "data/review"
    corpus_dir: str = "data/corpus"


@dataclass(frozen=True)
class SynthesizeConfig:
    total_examples: int = 3000
    mix_advice: float = 0.40
    mix_decision: float = 0.40
    mix_honesty: float = 0.10
    mix_restraint: float = 0.10
    generic_fraction: float = 0.10
    holdout_fraction: float = 0.10
    synthesis_model: str = "claude-sonnet-5"
    seed: int = 7
    generic_url: str = (
        "https://huggingface.co/datasets/databricks/databricks-dolly-15k"
        "/resolve/main/databricks-dolly-15k.jsonl"
    )
    generic_cache_path: str = "data/cache/dolly.jsonl"
    candidates_path: str = "data/sft_candidates.jsonl"
    rejects_path: str = "data/synth_rejects.jsonl"
    holdout_path: str = "data/holdout.json"
    dataset_path: str = "data/sft_dataset.jsonl"
    preferences_path: str = "data/preferences.jsonl"


@dataclass(frozen=True)
class TrainConfig:
    base_model: str = "Qwen/Qwen3.8-27B"
    epochs: int = 3
    learning_rate: float = 0.0001
    lora_r: int = 16
    lora_alpha: int = 32
    validation_fraction: float = 0.05
    n_evals: int = 5
    poll_seconds: int = 30
    price_per_million_tokens: float = 1.00
    min_charge_usd: float = 4.00
    models_path: str = "data/models.json"
    models_dir: str = "data/models"


@dataclass(frozen=True)
class EvaluateConfig:
    eval_dir: str = "data/eval"
    seed: int = 7
    judge_mode: str = "human"
    draft_advice: int = 40
    draft_decision: int = 40
    draft_honesty: int = 20
    draft_restraint: int = 20
    min_per_family: int = 10
    unseen_max_similarity: float = 0.35
    contamination_threshold: float = 0.8
    generator_model: str = "claude-sonnet-5"
    judge_model: str = "claude-sonnet-5"
    batch_poll_seconds: int = 30
    gpt_model: str = "gpt-6.1-sol"
    gpt_max_output_tokens: int = 25000
    gpt_workers: int = 8
    hf_repo: str = "Qwen/Qwen3.8-27B"
    hf_revision: str = "37561816e66b5b9153b1b64c10968c18c1e6f4a0"
    modal_gpu: str = "A100-80GB"
    chunk_size: int = 50
    max_tokens: int = 4096
    temperature: float = 0.7
    top_p: float = 0.8
    top_k: int = 20
    min_p: float = 0.0
    presence_penalty: float = 1.5
    claude_price_in_per_m: float = 2.00
    claude_price_out_per_m: float = 10.00
    gpt_price_in_per_m: float = 2.00
    gpt_price_out_per_m: float = 10.00
    modal_gpu_per_hour: float = 2.50
    style_model: str = "claude-haiku-5-5"
    style_price_in_per_m: float = 0.10
    style_price_out_per_m: float = 0.50

    @property
    def family_counts(self) -> dict[str, int]:
        """How many questions each eval family drafts, in family order."""
        return {"advice": self.draft_advice, "decision": self.draft_decision,
                "honesty": self.draft_honesty, "restraint": self.draft_restraint}


@dataclass(frozen=True)
class TasteConfig:
    dir: str = "data/taste"
    narrow_per_axis: int = 12
    holdout_per_axis: int = 3
    overgenerate: float = 1.25
    short_max_words: int = 120
    pair_model: str = "claude-sonnet-5"
    seed: int = 7


@dataclass(frozen=True)
class Config:
    extract: ExtractConfig = field(default_factory=ExtractConfig)
    capture: CaptureConfig = field(default_factory=CaptureConfig)
    enrich: EnrichConfig = field(default_factory=EnrichConfig)
    synthesize: SynthesizeConfig = field(default_factory=SynthesizeConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    evaluate: EvaluateConfig = field(default_factory=EvaluateConfig)
    taste: TasteConfig = field(default_factory=TasteConfig)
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


def _build_capture(section: dict[str, Any]) -> CaptureConfig:
    return _build_section(CaptureConfig, section)


def _build_enrich(section: dict[str, Any]) -> EnrichConfig:
    return _build_section(EnrichConfig, section, ("blocklist_extra", "trails_only_domains"))


def _build_synthesize(section: dict[str, Any]) -> SynthesizeConfig:
    return _build_section(SynthesizeConfig, section)


def _build_train(section: dict[str, Any]) -> TrainConfig:
    return _build_section(TrainConfig, section)


def _build_evaluate(section: dict[str, Any]) -> EvaluateConfig:
    return _build_section(EvaluateConfig, section)


def _build_taste(section: dict[str, Any]) -> TasteConfig:
    return _build_section(TasteConfig, section)


def load_config(path: str | Path = "config.yaml") -> Config:
    path = Path(path)
    raw: dict[str, Any] = {}
    if path.exists():
        raw = yaml.safe_load(path.read_text()) or {}
    return Config(
        extract=_build_extract(raw.get("extract") or {}),
        capture=_build_capture(raw.get("capture") or {}),
        enrich=_build_enrich(raw.get("enrich") or {}),
        synthesize=_build_synthesize(raw.get("synthesize") or {}),
        train=_build_train(raw.get("train") or {}),
        evaluate=_build_evaluate(raw.get("evaluate") or {}),
        taste=_build_taste(raw.get("taste") or {}),
        raw=raw,
    )


def load_env_file(path: str | Path = ".env", environ: MutableMapping[str, str] | None = None) -> None:
    """Fill names the shell left unset (or blank) from a git-ignored `.env` of
    NAME=value lines; `export ` and surrounding quotes are allowed. A value
    already set in the shell always wins. Values are never printed."""
    environ = os.environ if environ is None else environ
    path = Path(path)
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = line.removeprefix("export ").split("=", 1)
        name, value = name.strip(), value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        if name and not environ.get(name, "").strip():
            environ[name] = value


def require_env(name: str) -> str:
    value = os.environ.get(name, "")
    if not value.strip():
        raise MissingSecretError(
            f"{name} is not set. Export it in your shell or add it to .env; "
            "secrets are never read from config.yaml."
        )
    return value
