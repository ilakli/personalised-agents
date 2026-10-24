"""Summarise fetched pages with Claude Haiku via the Batches API. Prompt
construction and result application are pure; the network lives behind the
injected BatchClient."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Sequence

from personalised_agents.claude_batch import NO_THINKING
from personalised_agents.enrich.fetch import PageRecord, write_page

PROMPT = """Summarise this web page in 3-5 sentences for a personal reading
archive. Lead with what the page is about; name the concrete topics,
technologies, or ideas it covers. Do not add information that is not in the
text.

Title: {title}
URL: {url}

Page text:
{text}"""


def build_summary_requests(
    pages: Sequence[PageRecord], *, model: str, text_limit: int
) -> list[dict]:
    requests = []
    for page in pages:
        if page.status != "ok" or not page.text:
            continue
        content = PROMPT.format(
            title=page.title or "(untitled)",
            url=page.url,
            text=page.text[:text_limit],
        )
        requests.append(
            {
                "custom_id": page.page_id,
                "params": {
                    "model": model,
                    "max_tokens": 512,
                    "thinking": NO_THINKING,
                    "messages": [{"role": "user", "content": content}],
                },
            }
        )
    return requests


def apply_summaries(
    pages: Sequence[PageRecord], texts: dict[str, str]
) -> list[PageRecord]:
    result = []
    for page in pages:
        summary = texts.get(page.page_id, "").strip()
        if not summary:
            summary = page.title or page.url
        result.append(replace(page, summary=summary))
    return result


def summarise_pages(
    pages: Sequence[PageRecord],
    client,
    *,
    model: str,
    text_limit: int,
    pages_dir: str | Path,
) -> list[PageRecord]:
    requests = build_summary_requests(pages, model=model, text_limit=text_limit)
    texts = client.run(requests)
    summarised = apply_summaries(pages, texts)
    for page in summarised:
        write_page(page, Path(pages_dir))
    return summarised
