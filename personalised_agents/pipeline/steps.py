"""The state rules for every step of the four phases (spec §2). Each
function reads Snapshot facts and returns a Step; none writes anything or
reaches a network."""

from __future__ import annotations

import functools
from dataclasses import asdict, dataclass, field

from personalised_agents.enrich.intent import (
    effective_narratives,
    global_bundle,
    intent_id,
    undecided_intent,
)
from personalised_agents.evaluate.evalset import old_families
from personalised_agents.pipeline.actions import KEY_ENV
from personalised_agents.pipeline.snapshot import Snapshot, UnreadableFile
from personalised_agents.synthesize.candidates import EXAMPLE_TYPES

ACTIONABLE = ("review", "ready", "stale")


@dataclass
class Step:
    id: str
    title: str
    state: str
    summary: str = ""
    blocked_by: list[str] = field(default_factory=list)
    tab: str | None = None
    hint: str | None = None
    actions: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def _n(count: int, noun: str) -> str:
    return f"{count:,} {noun}" + ("" if count == 1 else "s")


def _blocked(step_id: str, title: str, *needs: str, summary: str = "") -> Step:
    return Step(step_id, title, "blocked", summary=summary, blocked_by=list(needs))


def _guarded(title: str):
    """A step whose input file cannot be parsed is blocked on that file (the
    Snapshot names it) instead of failing the whole status. The step id is
    the function name without `_step`."""
    def wrap(rule):
        step_id = rule.__name__.removesuffix("_step")

        @functools.wraps(rule)
        def guarded(*args) -> Step:
            try:
                return rule(*args)
            except UnreadableFile as error:
                return _blocked(step_id, title, str(error))
        return guarded
    return wrap


def _with_key(s: Snapshot, step_id: str, title: str, state: str, action: str, key: str,
              summary: str) -> Step:
    """A runnable step, or blocked on the API key its action needs."""
    if not s.has_key(key):
        return _blocked(step_id, title, f"{KEY_ENV[key]} (set it in your shell or the app)",
                        summary=summary)
    return Step(step_id, title, state, summary=summary, actions=[action])


def _newer(s: Snapshot, path, than) -> bool:
    return (s.mtime(path) or 0) > (s.mtime(than) or 0)


# -- phase 1: curate data ---------------------------------------------------------

@_guarded("extract")
def extract_step(s: Snapshot) -> Step:
    count = s.history_count
    if count is None:
        return Step("extract", "extract", "ready", summary="no browser history read yet",
                    actions=["extract"])
    return Step("extract", "extract", "done", summary=_n(count, "visit"))


@_guarded("domains")
def domains_step(s: Snapshot) -> Step:
    title = "domains"
    if s.history_count is None:
        return _blocked("domains", title, "browser history (extract)")
    candidates = s.domain_candidates
    if candidates is None:
        return Step("domains", title, "ready", summary="candidate domains not listed yet",
                    actions=["enrich-filter"])
    if _newer(s, s.history_path, s.domains_path):
        return Step("domains", title, "stale", summary="history is newer than the domain list",
                    actions=["enrich-filter"])
    if s.kept_domains == 0:
        return Step("domains", title, "review", summary=f"{_n(len(candidates), 'domain')} to review",
                    tab="domains")
    return Step("domains", title, "done", summary=f"{s.kept_domains:,} kept of {len(candidates):,}",
                tab="domains")


@_guarded("corpus")
def corpus_step(s: Snapshot) -> Step:
    title = "corpus"
    if s.kept_domains == 0:
        return _blocked("corpus", title, "kept domains (review the domains tab)")
    pages = s.pages
    if not pages:
        return _with_key(s, "corpus", title, "ready", "enrich-confirmed", "anthropic",
                         "kept domains not fetched yet")
    unsummarised = [p for p in pages if p.status == "ok" and not p.summary]
    if unsummarised:
        return _with_key(s, "corpus", title, "ready", "enrich-confirmed", "anthropic",
                         f"{_n(len(unsummarised), 'page')} still to summarise")
    if not s.clusters:
        return _with_key(s, "corpus", title, "ready", "enrich-recluster", "anthropic",
                         f"{_n(len(pages), 'page')} · no clusters yet")
    return Step("corpus", title, "done",
                summary=f"{_n(len(pages), 'page')} · {_n(len(s.clusters), 'cluster')}")


@_guarded("intent")
def intent_step(s: Snapshot) -> Step:
    title = "intent"
    if not s.clusters:
        return _blocked("intent", title, "clusters (corpus)")
    records = [r for r in s.intent_records if r.kind == "cluster"]
    if not records:
        return _with_key(s, "intent", title, "ready", "enrich-intent", "anthropic", "no narratives yet")
    if _newer(s, s.clusters_path, s.intent_path):
        return _with_key(s, "intent", title, "stale", "enrich-intent", "anthropic",
                         "clusters changed since the narratives were written")
    failed = sum(1 for cid in s.intent_rejects if cid.startswith("intent-cluster-"))
    undecided = undecided_intent(records, s.decisions)
    if undecided:
        extra = f" · {failed} failed, re-run after reviewing" if failed else ""
        return Step("intent", title, "review",
                    summary=f"{len(undecided)} of {len(records)} to review{extra}", tab="intent")
    if failed:
        # enrich --intent drafts the global card only once every cluster has a record.
        return _with_key(s, "intent", title, "ready", "enrich-intent", "anthropic",
                         f"{_n(failed, 'narrative')} failed validation — re-run to retry")
    kept = [cid for cid in effective_narratives(records, s.decisions) if cid is not None]
    if not kept:
        return Step("intent", title, "review", summary="every narrative was rejected — edit at least one",
                    tab="intent")
    return Step("intent", title, "done", summary=f"{len(kept)} kept of {len(records)}", tab="intent")


@_guarded("global card")
def global_step(s: Snapshot, intent: Step) -> Step:
    title = "global card"
    if intent.state != "done":
        return _blocked("global", title, "reviewed intent narratives")
    records = [r for r in s.intent_records if r.kind == "cluster"]
    effective = effective_narratives(records, s.decisions)
    narratives = [effective[cid] for cid in sorted(k for k in effective if k is not None)]
    expected = intent_id(global_bundle(narratives))
    card = next((r for r in s.intent_records if r.kind == "global"), None)
    if card is None:
        summary = ("the last draft failed validation — re-run to retry"
                   if "intent-global" in s.intent_rejects else "not drafted yet")
        return _with_key(s, "global", title, "ready", "enrich-intent", "anthropic", summary)
    if card.intent_id != expected:
        return _with_key(s, "global", title, "stale", "enrich-intent", "anthropic",
                         "narratives changed since the card was drafted")
    verdict = s.decisions.get(card.intent_id)
    if verdict is None or verdict.mode != "intent":
        return Step("global", title, "review", summary="1 card to review", tab="intent")
    if verdict.verdict == "reject":
        # Re-running reuses a card whose narratives are unchanged: edit it instead.
        return Step("global", title, "review", summary="rejected — edit it in the intent tab instead",
                    tab="intent")
    return Step("global", title, "done", summary="reviewed", tab="intent")


# -- phase 2: prepare evals --------------------------------------------------------

@_guarded("eval set")
def evalset_step(s: Snapshot, global_card: Step) -> Step:
    title = "eval set"
    evalset, error = s.evalset_or_error
    if error:
        return Step("evalset", title, "stale", summary="evalset.json cannot be trusted", hint=error,
                    actions=["evaluate-refreeze"])
    if evalset is not None:
        if evalset.holdout_fraction != s.config.synthesize.holdout_fraction:
            outdated = "synthesize.holdout_fraction changed since freezing"
        elif old_families(evalset):
            outdated = "frozen with the old question families"
        else:
            return Step("evalset", title, "done", summary=f"{_n(len(evalset.items), 'question')} frozen")
        if s.draft_is_current:  # already redrafted: re-freezing replaces the set
            return Step("evalset", title, "review", summary="a new draft is ready to replace the frozen set",
                        hint=f"Edit {s.eval_paths.draft} (delete or reword questions), then re-freeze it.",
                        actions=["evaluate-refreeze"])
        return _with_key(s, "evalset", title, "stale", "evaluate-rebuild", "anthropic", outdated)
    if s.build_pending:
        return _with_key(s, "evalset", title, "ready", "evaluate-build", "anthropic",
                         "a drafting batch is waiting to be collected")
    paths = s.eval_paths
    if paths.draft.exists() and paths.manifest.exists():
        return Step("evalset", title, "review", summary="the draft is ready for your edits",
                    hint=f"Edit {paths.draft} (delete or reword questions), then freeze it.",
                    actions=["evaluate-freeze"])
    if global_card.state != "done":
        return _blocked("evalset", title, "a reviewed global card")
    return _with_key(s, "evalset", title, "ready", "evaluate-build", "anthropic", "not drafted yet")


@_guarded("taste")
def taste_step(s: Snapshot) -> Step:
    title = "taste"
    if not s.clusters:
        return _blocked("taste", title, "clusters (corpus)")
    if s.taste_pending:
        return _with_key(s, "taste", title, "ready", "taste-build", "anthropic",
                         "a pair batch is waiting to be collected")
    if not s.taste_pool:
        return _with_key(s, "taste", title, "ready", "taste-build", "anthropic", "no pairs yet")
    decided = len(s.taste_verdicts)
    if s.taste_open:
        return Step("taste", title, "review",
                    summary=f"{decided} picked · {len(s.taste_open)} to go at most", tab="taste")
    settled = [f"{axis} {side}" for axis, side in s.taste_states.items() if side not in ("open", "capped")]
    return Step("taste", title, "done",
                summary=f"{_n(decided, 'pick')} · " + (", ".join(settled) or "no clear preferences"),
                tab="taste")


@_guarded("style")
def style_step(s: Snapshot, taste: Step) -> Step:
    title = "style"
    if taste.state != "done":
        return _blocked("style", title, "your picks (taste)")
    stored = s.stored_profile
    if stored is None:
        return Step("style", title, "ready", summary="not drafted yet", actions=["taste-profile"])
    derived = s.derived_profile
    if derived is None or stored.profile_id != derived.profile_id:
        return Step("style", title, "stale", summary="your picks changed since the profile was drafted",
                    actions=["taste-profile"])
    if s.style is None:
        return Step("style", title, "review", summary="1 profile to review", tab="style")
    return Step("style", title, "done", summary="reviewed", tab="style")


@_guarded("modal")
def modal_step(s: Snapshot) -> Step:
    if s.modal_ready:
        return Step("modal", "modal", "done", summary="connected")
    return Step("modal", "modal", "ready", summary="not connected", actions=["modal-connect"])


@_guarded("smoke test")
def smoke_step(s: Snapshot) -> Step:
    title = "smoke test"
    if not s.modal_ready:
        return _blocked("smoke", title, "Modal (connect it)")
    smoke = s.smoke
    if smoke and smoke.get("passed"):
        return Step("smoke", title, "done", summary="passed")
    return Step("smoke", title, "ready", summary="the last run failed" if smoke else "not run yet",
                actions=["evaluate-smoke"])


def _to_go(missing: int, judgements: int) -> str:
    parts = []
    if missing:
        parts.append(_n(missing, "answer"))
    if judgements:
        parts.append(_n(judgements, "judgement"))
    return " and ".join(parts) + " to go" if parts else ""


def _waiting(summary: str, run) -> str:
    if not (run.pending_judge or run.pending_style):
        return summary
    if run.pending_judge and run.pending_style:
        note = "judge and style batches are waiting to be collected"
    elif run.pending_style:
        note = "a style batch is waiting to be collected"
    else:
        note = "a judge batch is waiting to be collected"
    return f"{summary} · {note}" if summary else note


@_guarded("baselines")
def baselines_step(s: Snapshot, evalset: Step, style: Step) -> Step:
    title = "baselines"
    needs = []
    if evalset.state != "done":
        needs.append("a frozen eval set")
    if not s.modal_ready:
        needs.append("Modal (connect it)")
    if style.state != "done":
        needs.append("a reviewed style profile")
    if needs:
        return _blocked("baselines", title, *needs)
    run = s.run_plan
    names = {"base", "cheatsheet"} | ({"gpt"} if s.has_key("openai") else set())
    missing = sum(len(run.plan.get(name, [])) for name in names)
    judgements = (sum(1 for b in run.battles if b.first in names and b.second in names)
                  + sum(1 for c in run.checks if c[1] in names)
                  + sum(1 for c in run.style_checks if c[1] in names))
    if missing or judgements or run.pending_judge or run.pending_style:
        summary = _waiting(_to_go(missing, judgements), run)
        if judgements or run.pending_judge or run.pending_style:
            return _with_key(s, "baselines", title, "ready", "evaluate-run", "anthropic", summary)
        return Step("baselines", title, "ready", summary=summary, actions=["evaluate-run"])
    if s.config.evaluate.judge_mode == "human":
        done_baseline = next((m for m in s.human_arena if m.primary_arm != "finetuned" and m.complete), None)
        if done_baseline is not None:
            return Step("baselines", title, "done", summary=done_baseline.one_line(), tab="arena")
        return Step("baselines", title, "done", summary="answers ready (blind test in arena)", tab="arena")
    check = s.pretraining
    if check is None:
        return Step("baselines", title, "done", summary="judged")
    ok, message = check
    if ok:
        return Step("baselines", title, "done", summary="pre-training check: OK", hint=message)
    return Step("baselines", title, "review", summary="pre-training check: WARNING",
                hint=f"{message} See {s.eval_paths.report}.")


# -- phase 3: train ------------------------------------------------------------------

@_guarded("synthesize")
def synthesize_step(s: Snapshot, global_card: Step, style: Step) -> Step:
    title = "synthesize"
    needs = []
    if global_card.state != "done":
        needs.append("a reviewed global card")
    if style.state != "done":
        needs.append("a reviewed style profile")
    if needs:
        return _blocked("synthesize", title, *needs)
    count = s.candidates_count
    if not count:
        return _with_key(s, "synthesize", title, "ready", "synthesize", "anthropic", "no candidates yet")
    if s.candidate_types - set(EXAMPLE_TYPES):
        return _with_key(s, "synthesize", title, "stale", "synthesize", "anthropic",
                         f"{_n(count, 'candidate')} made with the old example types")
    if _newer(s, s.intent_path, s.candidates_path):
        return _with_key(s, "synthesize", title, "stale", "synthesize", "anthropic",
                         f"{_n(count, 'candidate')}, older than the intent narratives")
    reviewed = s.style_reviewed_at
    if reviewed is not None and reviewed > (s.mtime(s.candidates_path) or 0):
        return _with_key(s, "synthesize", title, "stale", "synthesize", "anthropic",
                         f"{_n(count, 'candidate')}, older than the style profile")
    return Step("synthesize", title, "done", summary=_n(count, "candidate"))


@_guarded("examples")
def examples_step(s: Snapshot, synthesize: Step) -> Step:
    if synthesize.state != "done":
        return _blocked("examples", "examples", "fresh candidates (synthesize)")
    selection = s.selection
    if selection is None:
        return _blocked("examples", "examples", "candidates (synthesize)")
    flagged = selection.counts["needs_review"]
    if flagged:
        return Step("examples", "examples", "review", summary=f"{flagged:,} flagged to review", tab="examples")
    return Step("examples", "examples", "done", summary="nothing flagged left", tab="examples")


@_guarded("export")
def export_step(s: Snapshot, synthesize: Step) -> Step:
    if synthesize.state != "done":
        return _blocked("export", "export", "fresh candidates (synthesize)")
    rows = s.dataset_rows
    if rows is None:
        return Step("export", "export", "ready", summary="not exported yet", actions=["export"])
    inputs = [t for t in (s.mtime(s.candidates_path), s.latest_examples_decision) if t is not None]
    if inputs and (s.mtime(s.dataset_path) or 0) < max(inputs):
        return Step("export", "export", "stale", summary="candidates or reviews changed since the export",
                    actions=["export"])
    return Step("export", "export", "done", summary=_n(rows, "example"))


@_guarded("train")
def train_step(s: Snapshot, export: Step) -> Step:
    title = "train"
    registry, error = s.registry_or_error
    if error:
        return _blocked("train", title, f"a readable models.json ({error})")
    running = registry.in_flight()
    if running is not None:
        return _with_key(s, "train", title, "ready", "train", "together",
                         f"run {running.run_id} is {running.phase} on Together — run to resume")
    if export.state != "done":
        return _blocked("train", title, "an up-to-date training set (export)")
    current = next((r for r in registry.runs if r.run_id == registry.current), None)
    if current is not None and current.adapter_verified:
        if current.dataset.get("sha256") == s.dataset_sha:
            return Step("train", title, "done", summary=f"adapter from run {current.run_id}")
        return _with_key(s, "train", title, "stale", "train", "together",
                         f"the training set changed since run {current.run_id}")
    return _with_key(s, "train", title, "ready", "train", "together", "not trained yet")


# -- phase 4: compare ----------------------------------------------------------------

@_guarded("adapter smoke")
def adapter_smoke_step(s: Snapshot) -> Step:
    title = "adapter smoke"
    adapter = s.adapter
    if adapter is None:
        return _blocked("adapter_smoke", title, "a trained adapter (train)")
    if not s.modal_ready:
        return _blocked("adapter_smoke", title, "Modal (connect it)")
    smoke = s.smoke or {}
    this_adapter = smoke.get("adapter_sha256") == adapter.sha256
    if this_adapter and smoke.get("passed"):
        return Step("adapter_smoke", title, "done", summary="passed with the adapter")
    summary = "the last run with this adapter failed" if this_adapter else "not run with this adapter yet"
    return Step("adapter_smoke", title, "ready", summary=summary, actions=["evaluate-smoke"])


@_guarded("fine-tuned eval")
def finetuned_step(s: Snapshot, evalset: Step) -> Step:
    title = "fine-tuned eval"
    needs = []
    if s.adapter is None:
        needs.append("a trained adapter (train)")
    if evalset.state != "done":
        needs.append("a frozen eval set")
    if not s.modal_ready:
        needs.append("Modal (connect it)")
    if needs:
        return _blocked("finetuned", title, *needs)
    run = s.run_plan
    missing = len(run.plan.get("finetuned", []))
    judgements = (sum(1 for b in run.battles if "finetuned" in (b.first, b.second))
                  + sum(1 for c in run.checks if c[1] == "finetuned")
                  + sum(1 for c in run.style_checks if c[1] == "finetuned"))
    if missing or judgements or run.pending_judge or run.pending_style:
        summary = _waiting(_to_go(missing, judgements), run)
        if judgements or run.pending_judge or run.pending_style:
            return _with_key(s, "finetuned", title, "ready", "evaluate-run", "anthropic", summary)
        return Step("finetuned", title, "ready", summary=summary, actions=["evaluate-run"])
    if s.config.evaluate.judge_mode == "human":
        matchup = next((m for m in s.human_arena if m.primary_arm == "finetuned"), None)
        if matchup is not None:
            state = "done" if matchup.complete else "review"
            return Step("finetuned", title, state, summary=matchup.one_line(), tab="arena")
        return Step("finetuned", title, "done", summary="answers ready", tab="arena")
    return Step("finetuned", title, "done", summary=s.leaderboard_line or "judged")
