"""Pure-Python local memory search over data/captures/ and data/corpus/pages/.

Exposed via the local MCP server (`pa_search_memory` and `pa_read_memory`) so
an agent running your fine-tuned model can retrieve exact facts from your
browsing captures, imported notes/books, and curated corpus without storing
fragile factual details inside LoRA weights."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

from personalised_agents.capture.store import clean_url, load_captures
from personalised_agents.enrich.fetch import load_pages
from personalised_agents.enrich.filtering import is_blocked_url

TOKEN_RE = re.compile(r"[a-z0-9]{2,}")
STOPWORDS = frozenset({
    "the", "and", "for", "that", "this", "with", "from", "have", "what",
    "was", "were", "are", "not", "but", "you", "your", "about", "into",
    "when", "where", "which", "who", "how", "can", "did", "does", "all",
    "any", "has", "had", "its", "our", "out", "one", "two", "just",
})


@dataclass(frozen=True)
class MemoryDoc:
    page_id: str
    url: str
    title: str
    domain: str
    summary: str
    text: str
    source: str
    date: str


def _tokenize(text: str) -> list[str]:
    return [t for t in TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]


def load_memory_docs(
    captures_dir: str | Path,
    corpus_dir: str | Path,
    *,
    blocklist_extra: Sequence[str] = (),
) -> list[MemoryDoc]:
    """Load and deduplicate local captures and curated corpus pages."""
    by_id: dict[str, MemoryDoc] = {}

    pages_dir = Path(corpus_dir) / "pages"
    if pages_dir.exists():
        for page in load_pages(pages_dir):
            if page.url and is_blocked_url(page.url, blocklist_extra):
                continue
            by_id[page.page_id] = MemoryDoc(
                page_id=page.page_id,
                url=page.url,
                title=page.title or "",
                domain=page.domain or "",
                summary=page.summary or "",
                text=page.text or "",
                source="corpus",
                date=page.fetched_at or "",
            )

    cap_path = Path(captures_dir)
    if cap_path.exists():
        for cap in load_captures(cap_path).values():
            if cap.url and is_blocked_url(cap.url, blocklist_extra):
                continue
            existing = by_id.get(cap.page_id)
            cap_text = cap.text or ""
            if existing is not None:
                best_text = cap_text if len(cap_text) >= len(existing.text) else existing.text
                by_id[cap.page_id] = MemoryDoc(
                    page_id=cap.page_id,
                    url=cap.url or existing.url,
                    title=cap.title or existing.title,
                    domain=cap.domain or existing.domain,
                    summary=existing.summary,
                    text=best_text,
                    source=f"capture:{cap.source}",
                    date=cap.captured_at or existing.date,
                )
            else:
                by_id[cap.page_id] = MemoryDoc(
                    page_id=cap.page_id,
                    url=cap.url,
                    title=cap.title or "",
                    domain=cap.domain or "",
                    summary="",
                    text=cap_text,
                    source=f"capture:{cap.source}",
                    date=cap.captured_at or "",
                )

    return list(by_id.values())


def _excerpt(text: str, terms: Sequence[str], max_chars: int = 360) -> str:
    clean = " ".join(text.split())
    if len(clean) <= max_chars:
        return clean
    lower = clean.lower()
    pos = -1
    for term in terms:
        idx = lower.find(term)
        if idx != -1 and (pos == -1 or idx < pos):
            pos = idx
    if pos == -1:
        return clean[:max_chars].rstrip() + "..."
    start = max(0, pos - max_chars // 3)
    end = min(len(clean), start + max_chars)
    prefix = "..." if start > 0 else ""
    suffix = "..." if end < len(clean) else ""
    return f"{prefix}{clean[start:end].strip()}{suffix}"


def _field_score(tokens: Iterable[str], counts: Counter[str], idf: dict[str, float], weight: float) -> float:
    score = 0.0
    for term in tokens:
        tf = counts.get(term, 0)
        if tf:
            score += weight * idf[term] * (1.0 + math.log(tf))
    return score


def search_memory(
    query: str,
    captures_dir: str | Path,
    corpus_dir: str | Path,
    *,
    domain: str | None = None,
    limit: int = 5,
    blocklist_extra: Sequence[str] = (),
) -> list[dict[str, object]]:
    """Search local captures and corpus pages by weighted BM25-style relevance."""
    q = query.strip()
    if not q:
        return []
    terms = list(dict.fromkeys(_tokenize(q)))
    if not terms:
        terms = [t for t in TOKEN_RE.findall(q.lower())]
    if not terms:
        return []

    docs = load_memory_docs(captures_dir, corpus_dir, blocklist_extra=blocklist_extra)
    if domain:
        needle = domain.strip().lower()
        docs = [d for d in docs if needle in d.domain.lower() or needle in d.url.lower()]
    if not docs:
        return []

    n_docs = len(docs)
    term_set = set(terms)
    doc_freq: Counter[str] = Counter()
    indexed: list[tuple[MemoryDoc, Counter[str], Counter[str], Counter[str], Counter[str]]] = []

    for doc in docs:
        t_title = Counter(TOKEN_RE.findall(doc.title.lower()))
        t_url = Counter(TOKEN_RE.findall(f"{doc.domain} {doc.url}".lower()))
        t_sum = Counter(TOKEN_RE.findall(doc.summary.lower()))
        t_body = Counter(TOKEN_RE.findall(doc.text.lower()))
        present = (set(t_title) | set(t_url) | set(t_sum) | set(t_body)) & term_set
        if not present:
            continue
        for term in present:
            doc_freq[term] += 1
        indexed.append((doc, t_title, t_url, t_sum, t_body))

    if not indexed:
        return []

    idf = {term: math.log((n_docs + 1.0) / (doc_freq[term] + 1.0)) + 1.0 for term in terms}
    phrase = q.lower()
    scored: list[tuple[float, MemoryDoc]] = []

    for doc, t_title, t_url, t_sum, t_body in indexed:
        score = (
            _field_score(terms, t_title, idf, 4.0)
            + _field_score(terms, t_url, idf, 2.5)
            + _field_score(terms, t_sum, idf, 2.0)
            + _field_score(terms, t_body, idf, 1.0)
        )
        # Coverage bonus when multiple distinct query terms match
        matched = sum(1 for t in terms if (t in t_title or t in t_url or t in t_sum or t in t_body))
        if len(terms) > 1:
            score *= 0.6 + 0.4 * (matched / len(terms))
        if len(phrase) >= 4:
            if phrase in doc.title.lower():
                score += 6.0
            elif phrase in doc.summary.lower() or phrase in doc.text.lower():
                score += 3.0
        scored.append((score, doc))

    scored.sort(key=lambda pair: (-pair[0], pair[1].date, pair[1].page_id))
    capped = max(1, min(limit, 20))
    results: list[dict[str, object]] = []
    for score, doc in scored[:capped]:
        body_source = doc.text or doc.summary or doc.title
        results.append({
            "page_id": doc.page_id,
            "title": doc.title,
            "url": doc.url,
            "domain": doc.domain,
            "source": doc.source,
            "date": doc.date,
            "score": round(score, 2),
            "summary": doc.summary,
            "snippet": _excerpt(body_source, terms),
        })
    return results


def read_memory(
    ref: str,
    captures_dir: str | Path,
    corpus_dir: str | Path,
    *,
    max_chars: int = 4000,
    blocklist_extra: Sequence[str] = (),
) -> dict[str, object] | None:
    """Fetch full text (up to max_chars) of one local capture/corpus page by page_id or URL."""
    target = ref.strip()
    if not target:
        return None
    cleaned = clean_url(target) if target.startswith(("http://", "https://")) else ""
    docs = load_memory_docs(captures_dir, corpus_dir, blocklist_extra=blocklist_extra)
    match = next(
        (d for d in docs if d.page_id == target or d.url == target or (cleaned and d.url == cleaned)),
        None,
    )
    if match is None:
        return None
    limit = max(200, min(max_chars, 20000))
    body = match.text or match.summary
    truncated = len(body) > limit
    return {
        "page_id": match.page_id,
        "title": match.title,
        "url": match.url,
        "domain": match.domain,
        "source": match.source,
        "date": match.date,
        "summary": match.summary,
        "text": body[:limit],
        "truncated": truncated,
    }
