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
from personalised_agents.evaluate.batches import pending_meta
from personalised_agents.evaluate.evalset import Evalset, EvalsetError, load_evalset
from personalised_agents.evaluate.planning import RunPlan, plan_run
from personalised_agents.evaluate.report import leaderboard, pretraining_check, reconcile
from personalised_agents.evaluate.store import EvalPaths, load_state, read_records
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
        return pending_meta(self.eval_paths.state, "build") is not None

    @cached_property
    def smoke(self) -> dict | None:
        return load_state(self.eval_paths.smoke) if self.eval_paths.smoke.exists() else None

    @cached_property
    def run_plan(self) -> RunPlan | None:
        evalset = self.evalset
        if evalset is None or evalset.holdout_fraction != self.config.synthesize.holdout_fraction:
            return None
        return plan_run(self.config, self.eval_paths, evalset, gpt_available=self.has_key("openai"))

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
