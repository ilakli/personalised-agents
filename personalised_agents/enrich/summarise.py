"""Summarise read pages with Claude Haiku via the Batches API. The reply is
strict JSON with a verdict: a page Haiku finds is not real content (a consent
notice, a sign-in prompt, an error page) becomes title-only. A page without a
valid reply keeps summary None, so the next run asks again. Prompt
construction and result application are pure; the network lives behind the
injected BatchClient."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any, Sequence

from personalised_agents.claude_batch import NO_THINKING, parse_json_reply
from personalised_agents.enrich.fetch import PageRecord, title_only, write_page

PROMPT = """Summarise one page from a person's browsing history for their
personal archive. Below is what could be read from it: its structured metadata
and, when available, its text.

First decide whether this describes the item the person looked at, or only
something in front of it: a cookie or consent notice, a sign-in or paywall
prompt, a bot check, an error page, or bare site navigation. A page whose text
is cut off by a paywall or sign-in is still usable when its title or metadata
says what the item is; then summarise what is there.

If it is usable, summarise it in 3-5 sentences. Lead with what the item
is (for example a book, a video, a product, a repository or an article) and
who made it; then name the concrete topics, technologies or ideas it covers.
Use only what is below; do not add information that is not there.

Reply with JSON only: {{"usable": true, "summary": "..."}}, or
{{"usable": false, "summary": ""}} when nothing here describes the item itself.

Title in the browser: {title}
URL: {url}
Kind: {kind}
Metadata:
{metadata}

Page text:
{text}"""

NO_TEXT = "(none: the page's text could not be read; use the metadata)"


def build_summary_requests(
    pages: Sequence[PageRecord], *, model: str, text_limit: int
) -> list[dict]:
    requests = []
    for page in pages:
        if page.status != "ok" or page.summary:
            continue
        content = PROMPT.format(
            title=page.title or "(untitled)",
            url=page.url,
            kind=page.kind,
            metadata=_metadata_lines(page.metadata),
            text=page.text[:text_limit] if page.text else NO_TEXT,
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


def _metadata_lines(metadata: dict[str, Any]) -> str:
    if not metadata:
        return "(none)"
    return "\n".join(
        f"{key}: {', '.join(value) if isinstance(value, list) else value}"
        for key, value in metadata.items()
    )


def parse_summary_reply(text: str) -> tuple[bool, str]:
    payload = parse_json_reply(text)
    if not isinstance(payload, dict) or not isinstance(payload.get("usable"), bool):
        raise ValueError("reply needs a boolean 'usable'")
    summary = payload.get("summary")
    summary = summary.strip() if isinstance(summary, str) else ""
    if payload["usable"] and not summary:
        raise ValueError("a usable page needs a summary")
    return payload["usable"], summary


def apply_summaries(
    pages: Sequence[PageRecord], texts: dict[str, str]
) -> list[PageRecord]:
    result = []
    for page in pages:
        if page.page_id in texts:
            page = _apply_reply(page, texts[page.page_id])
        if page.status != "ok" and not page.summary:
            page = replace(page, summary=page.title or page.url)
        result.append(page)
    return result


def _apply_reply(page: PageRecord, text: str) -> PageRecord:
    try:
        usable, summary = parse_summary_reply(text)
    except ValueError:
        return page
    if not usable:
        return title_only(page, "unusable: the summariser found no real content")
    return replace(page, summary=summary)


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
