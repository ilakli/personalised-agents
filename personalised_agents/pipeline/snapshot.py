"""Facts about a pipeline run, read lazily from data/ and the environment.
Every fact is a cached_property, so a test (or a caller that already knows
something) can preset any of them: Snapshot(config, facts={...})."""

from __future__ import annotations

import hashlib
import json
import os
from contextlib import contextmanager
from datetime import datetime
from functools import cached_property
from pathlib import Path
from typing import Mapping

from personalised_agents.config import Config
from personalised_agents.curate.store import Decision, load_effective_decisions
from personalised_agents.enrich.clusters import Cluster, load_clusters
from personalised_agents.enrich.fetch import PageRecord, load_pages
from personalised_agents.enrich.gate import read_candidates
from personalised_agents.enrich.intent import IntentRecord, read_intent
from personalised_agents.evaluate.arms import AdapterInfo, current_adapter
from personalised_agents.evaluate.backends import modal_configured
from personalised_agents.evaluate.batches import pending_meta
from personalised_agents.evaluate.evalset import Evalset, EvalsetError, load_evalset
from personalised_agents.evaluate.human import HumanArenaMatchup, summarize_human_arena
from personalised_agents.evaluate.planning import RunPlan, plan_run
from personalised_agents.evaluate.report import leaderboard, pretraining_check, reconcile
from personalised_agents.evaluate.sources import FAMILIES
from personalised_agents.evaluate.store import EvalPaths, load_state, read_records
from personalised_agents.export.cli import select_from_files
from personalised_agents.export.exporter import ExportResult
from personalised_agents.pipeline.actions import KEY_ENV
from personalised_agents.taste.narrowing import axis_states, open_pairs, taste_verdicts
from personalised_agents.taste.pool import Pair, TastePaths, read_pool
from personalised_agents.taste.profile import (
    StyleProfile,
    derive_profile,
    effective_style,
    read_profile,
    style_reviewed_at,
)
from personalised_agents.train.dataset import estimate_cost, load_dataset, split_rows
from personalised_agents.train.runs import Registry, RegistryError, load_registry


class UnreadableFile(Exception):
    """A data file that exists but cannot be parsed. The step that needs it is
    shown blocked on it, so one torn file never takes the whole status down."""

    def __init__(self, path: str | Path, error: Exception) -> None:
        super().__init__(f"a readable {path} ({type(error).__name__}: {error})")


@contextmanager
def reading(path: str | Path):
    """Re-raise a parse failure inside the block as UnreadableFile(path)."""
    try:
        yield
    except (ValueError, KeyError, TypeError, AttributeError) as error:
        raise UnreadableFile(path, error) from error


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
        self.taste_paths = TastePaths(Path(config.taste.dir))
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
        with reading(self.domains_path):
            return read_candidates(self.domains_path) if self.domains_path.exists() else None

    @cached_property
    def decisions(self) -> dict[str, Decision]:
        with reading(self.decisions_path):
            return load_effective_decisions(self.decisions_path)

    @cached_property
    def kept_domains(self) -> int:
        return sum(1 for d in self.decisions.values() if d.mode == "domains" and d.verdict == "keep")

    @cached_property
    def pages(self) -> list[PageRecord]:
        with reading(self.corpus_dir / "pages"):
            return load_pages(self.corpus_dir / "pages")

    @cached_property
    def clusters(self) -> list[Cluster]:
        with reading(self.clusters_path):
            return load_clusters(self.clusters_path)

    @cached_property
    def intent_records(self) -> list[IntentRecord]:
        with reading(self.intent_path):
            return read_intent(self.intent_path)

    @cached_property
    def intent_rejects(self) -> list[str]:
        """Custom ids that failed validation in the last enrich --intent run."""
        return [str(r.get("custom_id", "")) for r in read_records(self.corpus_dir / "intent_rejects.jsonl")]

    # -- phase 2 -------------------------------------------------------------

    @cached_property
    def evalset_or_error(self) -> tuple[Evalset | None, str | None]:
        try:
            return load_evalset(self.eval_paths.evalset), None
        except FileNotFoundError:
            return None, None
        except EvalsetError as error:
            return None, str(error)

    @property
    def evalset(self) -> Evalset | None:
        return self.evalset_or_error[0]

    @cached_property
    def build_pending(self) -> bool:
        with reading(self.eval_paths.state):
            return pending_meta(self.eval_paths.state, "build") is not None

    @cached_property
    def draft_is_current(self) -> bool:
        """Whether the draft on disk was built with today's holdout fraction and
        question families, so re-freezing it replaces an outdated set."""
        paths = self.eval_paths
        if not (paths.draft.exists() and paths.manifest.exists()):
            return False
        try:
            manifest = json.loads(paths.manifest.read_text(encoding="utf-8"))
            fraction = float(manifest["holdout_fraction"])
            families = {item["family"] for item in manifest.get("items", {}).values()}
        except (ValueError, KeyError, TypeError, AttributeError):
            return False
        return fraction == self.config.synthesize.holdout_fraction and families <= set(FAMILIES)
        try:
            return float(json.loads(paths.manifest.read_text(encoding="utf-8"))["holdout_fraction"])
        except (ValueError, KeyError, TypeError):
            return None

    @cached_property
    def taste_pool(self) -> list[Pair]:
        with reading(self.taste_paths.pool):
            return read_pool(self.taste_paths.pool)

    @cached_property
    def taste_pending(self) -> bool:
        with reading(self.taste_paths.state):
            return pending_meta(self.taste_paths.state, "pool") is not None

    @cached_property
    def taste_verdicts(self) -> dict[str, str]:
        return taste_verdicts(self.decisions, self.taste_pool)

    @cached_property
    def taste_open(self) -> list[Pair]:
        return open_pairs(self.taste_pool, self.taste_verdicts)

    @cached_property
    def taste_states(self) -> dict[str, str]:
        return axis_states(self.taste_pool, self.taste_verdicts)

    @cached_property
    def stored_profile(self) -> StyleProfile | None:
        with reading(self.taste_paths.profile):
            return read_profile(self.taste_paths.profile)

    @cached_property
    def derived_profile(self) -> StyleProfile | None:
        return derive_profile(self.taste_pool, self.taste_verdicts,
                              short_max_words=self.config.taste.short_max_words)

    @cached_property
    def style(self) -> StyleProfile | None:
        with reading(self.taste_paths.profile):
            return effective_style(self.taste_paths, self.decisions)

    @cached_property
    def style_reviewed_at(self) -> float | None:
        with reading(self.taste_paths.profile):
            return style_reviewed_at(self.taste_paths, self.decisions)

    @cached_property
    def smoke(self) -> dict | None:
        with reading(self.eval_paths.smoke):
            return load_state(self.eval_paths.smoke) if self.eval_paths.smoke.exists() else None

    @cached_property
    def run_plan(self) -> RunPlan | None:
        evalset = self.evalset
        if evalset is None or evalset.holdout_fraction != self.config.synthesize.holdout_fraction:
            return None
        with reading(self.eval_paths.root):  # state.json, records, the corpus, models.json
            return plan_run(self.config, self.eval_paths, evalset, gpt_available=self.has_key("openai"))

    @cached_property
    def human_arena(self) -> list[HumanArenaMatchup]:
        run = self.run_plan
        if run is None or not hasattr(run, "evalset"):
            return []
        return summarize_human_arena(run.evalset, run.ctx.arms, run.answers, self.decisions)

    @cached_property
    def outcomes(self) -> list:
        run = self.run_plan
        if run is None:
            return []
        return reconcile(run.evalset, read_records(self.eval_paths.judgments), run.ctx.arms,
                         judge_model=self.config.evaluate.judge_model, excluded=run.ctx.excluded)

    @cached_property
    def pretraining(self) -> tuple[bool, str] | None:
        return pretraining_check(self.outcomes, seed=self.config.evaluate.seed)

    @cached_property
    def leaderboard_line(self) -> str | None:
        run = self.run_plan
        if run is None:
            return None
        outcomes = self.outcomes
        present = [arm.name for arm in run.ctx.arms if any(arm.name in (o.a, o.b) for o in outcomes)]
        if len(present) < 2:
            return None
        board = leaderboard(outcomes, present)
        return " · ".join(f"{name} {board[name]:.0f}" for name in sorted(present, key=lambda n: -board[n]))

    # -- phase 3 -------------------------------------------------------------

    @cached_property
    def candidates_count(self) -> int | None:
        return self.count_lines(self.candidates_path)

    @cached_property
    def candidate_types(self) -> frozenset[str]:
        """The example types in the candidates file (empty when there is none)."""
        if not self.candidates_path.exists():
            return frozenset()
        with reading(self.candidates_path):
            lines = self.candidates_path.read_text(encoding="utf-8").split("\n")
            return frozenset(json.loads(line)["example_type"] for line in lines if line.strip())

    @cached_property
    def selection(self) -> ExportResult | None:
        with reading(self.candidates_path):
            return select_from_files(self.candidates_path, self.corpus_dir, self.decisions_path,
                                     holdout_fraction=self.config.synthesize.holdout_fraction)

    @cached_property
    def latest_examples_decision(self) -> float | None:
        with reading(self.decisions_path):
            stamps = [datetime.fromisoformat(d.ts).timestamp()
                      for d in self.decisions.values() if d.mode == "examples"]
            return max(stamps) if stamps else None

    @cached_property
    def dataset_sha(self) -> str | None:
        if not self.dataset_path.exists():
            return None
        return hashlib.sha256(self.dataset_path.read_bytes()).hexdigest()

    @cached_property
    def dataset_rows(self) -> int | None:
        return self.count_lines(self.dataset_path)

    @cached_property
    def registry_or_error(self) -> tuple[Registry | None, str | None]:
        try:
            return load_registry(self.config.train.models_path), None
        except RegistryError as error:
            return None, str(error)

    @cached_property
    def train_estimate(self) -> float | None:
        if not self.dataset_path.exists():
            return None
        dataset, problems = load_dataset(self.dataset_path)
        if problems:
            return None
        t = self.config.train
        train_rows, validation_rows = split_rows(dataset.rows, t.validation_fraction)
        return estimate_cost(
            train_rows, validation_rows, epochs=t.epochs, n_evals=t.n_evals,
            price_per_million_tokens=t.price_per_million_tokens, min_charge_usd=t.min_charge_usd,
        ).usd

    # -- phase 4 -------------------------------------------------------------

    @cached_property
    def adapter(self) -> AdapterInfo | None:
        return current_adapter(self.config.train.models_path)[0]
