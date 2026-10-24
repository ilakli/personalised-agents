"""The state rules for every step of the four phases (spec §2). Each
function reads Snapshot facts and returns a Step; none writes anything or
reaches a network."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

from personalised_agents.enrich.intent import (
    effective_narratives,
    global_bundle,
    intent_id,
    undecided_intent,
)
from personalised_agents.pipeline.actions import KEY_ENV
from personalised_agents.pipeline.snapshot import Snapshot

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

def extract_step(s: Snapshot) -> Step:
    count = s.history_count
    if count is None:
        return Step("extract", "extract", "ready", summary="no browser history read yet",
                    actions=["extract"])
    return Step("extract", "extract", "done", summary=_n(count, "visit"))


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
