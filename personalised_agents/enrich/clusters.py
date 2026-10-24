"""Interest clusters: TF-IDF vectors over title+summary, KMeans groups,
Claude-written labels. TF-IDF is deliberate — fully local, no extra API key;
the vectoriser can be swapped for embeddings later without changing the
interfaces here."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from personalised_agents.claude_batch import NO_THINKING
from personalised_agents.enrich.fetch import PageRecord

LABEL_PROMPT = """These web pages were grouped together as one browsing
interest. Reply with a short label for the interest (2-5 words) on the first
line, nothing else.

Pages:
{listing}"""


@dataclass(frozen=True)
class Cluster:
    cluster_id: int
    label: str
    page_ids: tuple[str, ...]
    top_domains: tuple[str, ...]
    size: int


def cluster_pages(
    pages: Sequence[PageRecord], *, n_clusters: int, random_state: int = 0
) -> list[list[PageRecord]]:
    pages = list(pages)
    if len(pages) < 2:
        return [pages] if pages else []

    from sklearn.cluster import KMeans
    from sklearn.feature_extraction.text import TfidfVectorizer

    documents = [f"{p.title}\n{p.summary or ''}" for p in pages]
    matrix = TfidfVectorizer(stop_words="english").fit_transform(documents)
    k = min(n_clusters, len(pages))
    labels = KMeans(n_clusters=k, random_state=random_state, n_init=10).fit_predict(matrix)

    groups: dict[int, list[PageRecord]] = {}
    for page, cluster in zip(pages, labels):
        groups.setdefault(int(cluster), []).append(page)
    ordered = sorted(groups.values(), key=len, reverse=True)
    return [group for group in ordered if group]


def build_label_requests(
    groups: Sequence[Sequence[PageRecord]], *, model: str, sample_size: int = 8
) -> list[dict]:
    requests = []
    for index, group in enumerate(groups):
        listing = "\n".join(
            f"- {page.title or page.url} ({page.domain})"
            for page in list(group)[:sample_size]
        )
        requests.append(
            {
                "custom_id": f"cluster-{index}",
                "params": {
                    "model": model,
                    "max_tokens": 64,
                    "thinking": NO_THINKING,
                    "messages": [
                        {"role": "user", "content": LABEL_PROMPT.format(listing=listing)}
                    ],
                },
            }
        )
    return requests


def parse_label(text: str) -> str:
    for line in text.splitlines():
        cleaned = line.strip().strip('"').strip("'").rstrip(".").strip()
        if cleaned:
            return cleaned[:60]
    return "Misc"


def label_clusters(
    groups: Sequence[Sequence[PageRecord]], client, *, model: str
) -> list[Cluster]:
    requests = build_label_requests(groups, model=model)
    texts = client.run(requests)
    clusters = []
    for index, group in enumerate(groups):
        domains = Counter(page.domain for page in group)
        clusters.append(
            Cluster(
                cluster_id=index,
                label=parse_label(texts.get(f"cluster-{index}", "")),
                page_ids=tuple(page.page_id for page in group),
                top_domains=tuple(domain for domain, _ in domains.most_common(3)),
                size=len(group),
            )
        )
    return clusters


def write_clusters(clusters: Sequence[Cluster], path: str | Path) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "clusters": [
            {
                "cluster_id": c.cluster_id,
                "label": c.label,
                "page_ids": list(c.page_ids),
                "top_domains": list(c.top_domains),
                "size": c.size,
            }
            for c in clusters
        ]
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return len(clusters)


def load_clusters(path: str | Path) -> list[Cluster]:
    path = Path(path)
    if not path.exists():
        return []
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [
        Cluster(
            cluster_id=int(c["cluster_id"]),
            label=str(c["label"]),
            page_ids=tuple(c["page_ids"]),
            top_domains=tuple(c["top_domains"]),
            size=int(c["size"]),
        )
        for c in raw.get("clusters", [])
    ]
