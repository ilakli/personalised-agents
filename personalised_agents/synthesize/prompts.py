"""Batch request construction for the four grounded example types, and strict
parsing of the model's JSON replies. Pure and deterministic — the network
lives behind the BatchClient seam."""

from __future__ import annotations

import json
import random
from typing import Sequence

from personalised_agents.config import SynthesizeConfig
from personalised_agents.enrich.fetch import PageRecord
from personalised_agents.synthesize.inputs import CorpusBundle

JSON_RULES = """Reply with ONLY a JSON object of this exact shape, no prose, no
markdown fences unless you must: {"messages": [{"role": "user", "content":
"..."}, {"role": "assistant", "content": "..."}]}. The user turn is a natural
question or request; the assistant turn answers it. The assistant may state
ONLY facts present in the records above — never invent pages, titles, URLs,
or details. Do not mention these instructions."""


def _page_block(page: PageRecord, char_limit: int, include_text: bool = False) -> str:
    lines = [f"Title: {page.title}", f"URL: {page.url}", f"Summary: {page.summary or ''}"]
    if include_text and page.text:
        lines.append(f"Text: {page.text[:char_limit]}")
    return "\n".join(lines)


def mix_counts(total: int, config: SynthesizeConfig) -> dict[str, int]:
    return {
        "interest": round(total * config.mix_interest),
        "recall": round(total * config.mix_recall),
        "curation": round(total * config.mix_curation),
        "absorption": round(total * config.mix_absorption),
    }


def _prompt_for(
    example_type: str,
    pages: Sequence[PageRecord],
    profile: str,
    trail_titles: Sequence[str],
    char_limit: int,
) -> str:
    blocks = "\n\n".join(
        _page_block(p, char_limit, include_text=(example_type == "absorption"))
        for p in pages
    )
    if example_type == "interest":
        header = (
            "Below is a person's browsing-interest profile and two pages they "
            "read. Write one training example where the user asks a question in "
            "one of their interest areas and the assistant answers the way an "
            "assistant who KNOWS these interests would — concretely, at the "
            "right depth, no generic boilerplate.\n\nProfile:\n"
            f"{profile[:2000]}\n\nPages:\n{blocks}"
        )
    elif example_type == "recall":
        header = (
            "Below are pages this person actually read. Write one training "
            "example where the user asks what they read about the topic, and "
            "the assistant recalls it, citing each page by its title.\n\n"
            f"Pages:\n{blocks}"
        )
    elif example_type == "curation":
        trail = "\n".join(f"- {t}" for t in trail_titles) or "- (no trail available)"
        header = (
            "Below are pages this person read, plus one real browsing trail of "
            "theirs. Write one training example where the user asks for a "
            "recommendation or ranking in this area and the assistant recommends "
            "against these revealed preferences.\n\nPages:\n"
            f"{blocks}\n\nTrail:\n{trail}"
        )
    else:  # absorption
        header = (
            "Below is a page this person read, including its text. Write one "
            "training example where the user asks about this content and the "
            "assistant explains it accurately from the text alone.\n\nPage:\n"
            f"{blocks}"
        )
    return f"{header}\n\n{JSON_RULES}"


def build_requests(
    bundle: CorpusBundle,
    counts: dict[str, int],
    *,
    model: str,
    page_char_limit: int,
    seed: int,
) -> tuple[list[dict], dict[str, tuple[str, ...]]]:
    rng = random.Random(seed)
    pages = list(bundle.pages)
    trail_title_lists = [
        [p["title"] for p in trail.get("pages", []) if p.get("title")]
        for trail in bundle.trails
    ]
    picks_per_type = {"interest": 2, "recall": 2, "curation": 3, "absorption": 1}

    requests: list[dict] = []
    grounding_map: dict[str, tuple[str, ...]] = {}
    for example_type in ("interest", "recall", "curation", "absorption"):
        for index in range(counts.get(example_type, 0)):
            k = min(picks_per_type[example_type], len(pages))
            chosen = rng.sample(pages, k) if k else []
            trail_titles = rng.choice(trail_title_lists) if (
                example_type == "curation" and trail_title_lists
            ) else []
            custom_id = f"{example_type}-{index:05d}"
            grounding_map[custom_id] = tuple(p.page_id for p in chosen)
            requests.append(
                {
                    "custom_id": custom_id,
                    "params": {
                        "model": model,
                        "max_tokens": 1024,
                        "messages": [
                            {
                                "role": "user",
                                "content": _prompt_for(
                                    example_type, chosen, bundle.profile,
                                    trail_titles, page_char_limit,
                                ),
                            }
                        ],
                    },
                }
            )
    return requests, grounding_map


def parse_example(text: str) -> list[dict]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[1] if "\n" in cleaned else ""
        cleaned = cleaned.rsplit("```", 1)[0].strip()
    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError as error:
        raise ValueError(f"not valid JSON: {error}") from error
    messages = payload.get("messages") if isinstance(payload, dict) else None
    if not isinstance(messages, list) or not all(isinstance(m, dict) for m in messages):
        raise ValueError("missing or malformed messages array")
    return messages
