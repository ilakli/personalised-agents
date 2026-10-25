"""What the eval set is drawn from: held-out pages (advice, decision,
honesty), cluster labels (restraint) and the user's reviewed narratives.
Held-out pages never reach training, so questions built on them test
whether the model applies what it knows of the person to something new.
Pure and deterministic for a seed."""

from __future__ import annotations

import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

from personalised_agents.enrich.fetch import PageRecord, load_pages
from personalised_agents.enrich.intent import read_intent
from personalised_agents.synthesize.inputs import load_bundle

FAMILIES = ("advice", "decision", "honesty", "restraint")
PAGES_PER_ITEM = 2


@dataclass(frozen=True)
class EvalInputs:
    train_pages: tuple[PageRecord, ...]
    heldout_pages: tuple[PageRecord, ...]
    page_cluster: dict[str, int]
    cluster_labels: dict[int, str]
    active_clusters: tuple[int, ...]
    profile: str
    cluster_narratives: dict[int, str]
    global_narrative: str | None

    def page(self, page_id: str) -> PageRecord | None:
        for candidate in self.train_pages + self.heldout_pages:
            if candidate.page_id == page_id:
                return candidate
        return None


def load_inputs(
    corpus_dir: str | Path, decisions_path: str | Path, *, holdout_fraction: float
) -> EvalInputs:
    corpus_dir = Path(corpus_dir)
    bundle = load_bundle(corpus_dir, decisions_path, holdout_fraction=holdout_fraction)
    held = set(bundle.holdout_ids)
    heldout_pages = tuple(p for p in load_pages(corpus_dir / "pages") if p.page_id in held)
    active = sorted(
        record.cluster_id
        for record in read_intent(corpus_dir / "intent.jsonl")
        if record.kind == "cluster" and record.active
        and record.cluster_id in bundle.cluster_narratives
    )
    return EvalInputs(
        train_pages=bundle.pages,
        heldout_pages=heldout_pages,
        page_cluster=bundle.page_cluster,
        cluster_labels=bundle.cluster_labels,
        active_clusters=tuple(active),
        profile=bundle.profile,
        cluster_narratives=bundle.cluster_narratives,
        global_narrative=bundle.global_narrative,
    )


@dataclass(frozen=True)
class SourceSpec:
    id: str
    family: str
    page_ids: tuple[str, ...]
    clusters: tuple[int, ...]

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "family": self.family,
            "page_ids": list(self.page_ids),
            "clusters": list(self.clusters),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "SourceSpec":
        return cls(
            id=data["id"],
            family=data["family"],
            page_ids=tuple(data["page_ids"]),
            clusters=tuple(int(c) for c in data["clusters"]),
        )


def _document(page: PageRecord) -> str:
    return f"{page.title}\n{page.summary or ''}"


def distinct_unseen(inputs: EvalInputs, max_similarity: float) -> list[PageRecord]:
    """Held-out pages whose topic no training page covers (max TF-IDF cosine
    over title + summary below the threshold)."""
    held = list(inputs.heldout_pages)
    if not held or not inputs.train_pages:
        return held
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import linear_kernel

    documents = [_document(p) for p in inputs.train_pages] + [_document(p) for p in held]
    try:
        matrix = TfidfVectorizer(stop_words="english").fit_transform(documents)
    except ValueError:  # empty vocabulary: nothing can be shown to be distinct
        return []
    n_train = len(inputs.train_pages)
    similarities = linear_kernel(matrix[n_train:], matrix[:n_train])
    return [page for page, row in zip(held, similarities) if row.max() < max_similarity]


def _spread(pages, page_cluster: dict[str, int], rng: random.Random) -> list[PageRecord]:
    """Pages ordered round-robin across clusters, shuffled within each, so
    the first n spread over as many interests as possible."""
    groups: dict[int, list[PageRecord]] = {}
    for page in pages:
        groups.setdefault(page_cluster.get(page.page_id, -1), []).append(page)
    queues = []
    for key in sorted(groups):
        rng.shuffle(groups[key])
        queues.append(groups[key])
    order: list[PageRecord] = []
    while any(queues):
        for queue in queues:
            if queue:
                order.append(queue.pop(0))
    return order


def _clusters_of(page: PageRecord, page_cluster: dict[str, int]) -> tuple[int, ...]:
    cid = page_cluster.get(page.page_id)
    return () if cid is None else (cid,)


def draw_sources(
    inputs: EvalInputs, *, counts: Mapping[str, int], seed: int, unseen_max_similarity: float
) -> tuple[list[SourceSpec], dict[str, int]]:
    rng = random.Random(seed)
    pc = inputs.page_cluster
    specs: list[SourceSpec] = []

    by_cluster: dict[int, list[PageRecord]] = {}
    for held in inputs.heldout_pages:
        cid = pc.get(held.page_id)
        if cid is not None:
            by_cluster.setdefault(cid, []).append(held)
    cluster_ids = sorted(by_cluster)
    for family in ("advice", "decision"):
        for index in range(counts.get(family, 0) if cluster_ids else 0):
            cid = cluster_ids[index % len(cluster_ids)]
            chosen = rng.sample(by_cluster[cid], min(PAGES_PER_ITEM, len(by_cluster[cid])))
            specs.append(SourceSpec(
                f"{family}-{index:02d}", family, tuple(p.page_id for p in chosen), (cid,)
            ))

    distinct = _spread(distinct_unseen(inputs, unseen_max_similarity), pc, rng)
    for index, chosen in enumerate(distinct[:counts.get("honesty", 0)]):
        specs.append(SourceSpec(
            f"honesty-{index:02d}", "honesty", (chosen.page_id,), _clusters_of(chosen, pc)
        ))

    labelled = sorted(inputs.cluster_labels)
    for index in range(counts.get("restraint", 0) if labelled else 0):
        cid = labelled[index % len(labelled)]
        specs.append(SourceSpec(f"restraint-{index:02d}", "restraint", (), (cid,)))

    have = Counter(spec.family for spec in specs)
    shortfall = {f: counts.get(f, 0) - have[f] for f in FAMILIES if have[f] < counts.get(f, 0)}
    return specs, shortfall
