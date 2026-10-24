"""Facts about a pipeline run, read lazily from data/ and the environment.
Every fact is a cached_property, so a test (or a caller that already knows
something) can preset any of them: Snapshot(config, facts={...})."""

from __future__ import annotations

import os
from functools import cached_property
from pathlib import Path
from typing import Mapping

from personalised_agents.config import Config
from personalised_agents.curate.store import Decision, load_effective_decisions
from personalised_agents.enrich.clusters import Cluster, load_clusters
from personalised_agents.enrich.fetch import PageRecord, load_pages
from personalised_agents.enrich.gate import read_candidates
from personalised_agents.enrich.intent import IntentRecord, read_intent
from personalised_agents.evaluate.backends import modal_configured
from personalised_agents.evaluate.store import EvalPaths, read_records
from personalised_agents.pipeline.actions import KEY_ENV


class Snapshot:
    def __init__(
        self,
        config: Config,
        *,
        environ: Mapping[str, str] | None = None,
        home: Path | None = None,
        facts: Mapping[str, object] | None = None,
    ) -> None:
        self.config = config
        self.environ = os.environ if environ is None else environ
        self.home = home
        self.history_path = Path(config.extract.output_path)
        self.domains_path = Path(config.enrich.review_dir) / "candidate_domains.json"
        self.corpus_dir = Path(config.enrich.corpus_dir)
        self.decisions_path = Path(config.enrich.decisions_path)
        self.intent_path = self.corpus_dir / "intent.jsonl"
        self.clusters_path = self.corpus_dir / "clusters.json"
        self.candidates_path = Path(config.synthesize.candidates_path)
        self.dataset_path = Path(config.synthesize.dataset_path)
        self.eval_paths = EvalPaths(Path(config.evaluate.eval_dir))
        for name, value in (facts or {}).items():
            self.__dict__[name] = value  # presets a cached_property

    @staticmethod
    def mtime(path: str | Path) -> float | None:
        try:
            return Path(path).stat().st_mtime
        except FileNotFoundError:
            return None

    @staticmethod
    def count_lines(path: str | Path) -> int | None:
        path = Path(path)
        if not path.exists():
            return None
        with path.open("rb") as handle:
            return sum(1 for line in handle if line.strip())

    def has_key(self, name: str) -> bool:
        return bool(self.environ.get(KEY_ENV[name], "").strip())

    @cached_property
    def modal_ready(self) -> bool:
        return modal_configured(self.environ, self.home)

    # -- phase 1 -------------------------------------------------------------

    @cached_property
    def history_count(self) -> int | None:
        return self.count_lines(self.history_path)

    @cached_property
    def domain_candidates(self) -> list[str] | None:
        return read_candidates(self.domains_path) if self.domains_path.exists() else None

    @cached_property
    def decisions(self) -> dict[str, Decision]:
        return load_effective_decisions(self.decisions_path)

    @cached_property
    def kept_domains(self) -> int:
        return sum(1 for d in self.decisions.values() if d.mode == "domains" and d.verdict == "keep")

    @cached_property
    def pages(self) -> list[PageRecord]:
        return load_pages(self.corpus_dir / "pages")

    @cached_property
    def clusters(self) -> list[Cluster]:
        return load_clusters(self.clusters_path)

    @cached_property
    def intent_records(self) -> list[IntentRecord]:
        return read_intent(self.intent_path)

    @cached_property
    def intent_rejects(self) -> list[str]:
        """Custom ids that failed validation in the last enrich --intent run."""
        return [str(r.get("custom_id", "")) for r in read_records(self.corpus_dir / "intent_rejects.jsonl")]
