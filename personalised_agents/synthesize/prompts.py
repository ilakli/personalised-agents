"""Batch request construction for the five grounded example types, and strict
parsing of the model's JSON replies. Pure and deterministic — the network
lives behind the BatchClient seam. Reviewed intent narratives are routed per
request (only the clusters the grounding pages belong to, plus the global
one) and embedded verbatim: the reviewed text is canonical."""

from __future__ import annotations

import json
import random
from typing import Sequence

from personalised_agents.claude_batch import NO_THINKING
from personalised_agents.config import SynthesizeConfig
from personalised_agents.enrich.fetch import PageRecord
from personalised_agents.synthesize.inputs import CorpusBundle

JSON_RULES = """Reply with ONLY a JSON object of this exact shape, no prose, no
markdown fences unless you must: {"messages": [{"role": "user", "content":
"..."}, {"role": "assistant", "content": "..."}]}. The user turn is a natural
question or request; the assistant turn answers it. The assistant may state
ONLY facts present in the records above — never invent pages, titles, URLs,
or details. Do not mention these instructions."""

SITUATING_RULE = """About this person (reviewed notes — treat as true background;
never quote, recap or mention them):
{narratives}

Where the person's situation genuinely bears on the question, the assistant
opens with ONE situating clause — never a recap of these notes. Where it does
not bear on the question, the assistant answers directly. The assistant never
adds figures, names or places that are not in the records above."""

SELF_QUESTIONS = (
    "why do I keep reading about {label}?",
    "what am I actually trying to figure out with all this {label} reading?",
    "what's changed in what I read about {label} lately?",
)

PICKS_PER_TYPE = {"interest": 2, "recall": 2, "curation": 3, "absorption": 1, "self": 2}
GROUNDED_TYPES = ("interest", "recall", "curation", "absorption")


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
        "self": round(total * config.mix_self),
    }


def route_narratives(bundle: CorpusBundle, pages: Sequence[PageRecord]) -> tuple[str, ...]:
    """Effective narratives for the clusters these pages belong to, in
    ascending cluster id, then the global narrative. Never the full set."""
    cluster_ids = sorted({
        bundle.page_cluster[p.page_id] for p in pages if p.page_id in bundle.page_cluster
    })
    routed = [bundle.cluster_narratives[c] for c in cluster_ids if c in bundle.cluster_narratives]
    if bundle.global_narrative:
        routed.append(bundle.global_narrative)
    return tuple(routed)


def _prompt_for(
    example_type: str,
    pages: Sequence[PageRecord],
    profile: str,
    trail_titles: Sequence[str],
    char_limit: int,
    narratives: Sequence[str] = (),
    label: str = "",
) -> str:
    blocks = "\n\n".join(
        _page_block(p, char_limit, include_text=(example_type == "absorption"))
        for p in pages
    )
    situating = ""
    if narratives and example_type != "self":
        situating = "\n\n" + SITUATING_RULE.format(narratives="\n".join(f"- {n}" for n in narratives))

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
    elif example_type == "absorption":
        if narratives:
            header = (
                "Below is a page this person read, including its text. Write one "
                "training example where the user asks about this content and the "
                "assistant explains, from the text alone, what on this page matters "
                "given what this person is doing, and why — accurately, adding no "
                "facts the text does not contain.\n\nPage:\n"
                f"{blocks}"
            )
        else:
            header = (
                "Below is a page this person read, including its text. Write one "
                "training example where the user asks about this content and the "
                "assistant explains it accurately from the text alone.\n\nPage:\n"
                f"{blocks}"
            )
    else:  # self
        questions = "\n".join(f"- {q.format(label=label)}" for q in SELF_QUESTIONS)
        notes = "\n".join(f"- {n}" for n in narratives)
        header = (
            "Below are reviewed notes about why a person reads a particular area, "
            "plus two pages from that area. Write one training example where the "
            "user asks the assistant about their OWN motivations — a natural "
            "rephrasing of one of these:\n"
            f"{questions}\n"
            "— and the assistant answers in evidence-shaped prose: specific to "
            "what this person actually does and reads (frequency, recency, "
            "direction, what they seem to be weighing), not a summary of the "
            "pages, no square-bracket tags, and no figures, names or places "
            "beyond the notes and pages below.\n\nNotes:\n"
            f"{notes}\n\nPages:\n{blocks}"
        )
    return f"{header}{situating}\n\n{JSON_RULES}"


def _request(custom_id: str, model: str, content: str) -> dict:
    return {
        "custom_id": custom_id,
        "params": {
            "model": model,
            "max_tokens": 2048,
            "thinking": NO_THINKING,
            "messages": [{"role": "user", "content": content}],
        },
    }


def build_requests(
    bundle: CorpusBundle,
    counts: dict[str, int],
    *,
    model: str,
    page_char_limit: int,
    seed: int,
) -> tuple[list[dict], dict[str, tuple[str, ...]], dict[str, tuple[str, ...]]]:
    rng = random.Random(seed)
    pages = list(bundle.pages)
    trail_title_lists = [
        [p["title"] for p in trail.get("pages", []) if p.get("title")]
        for trail in bundle.trails
    ]

    requests: list[dict] = []
    grounding_map: dict[str, tuple[str, ...]] = {}
    narrative_map: dict[str, tuple[str, ...]] = {}

    for example_type in GROUNDED_TYPES:
        for index in range(counts.get(example_type, 0)):
            k = min(PICKS_PER_TYPE[example_type], len(pages))
            chosen = rng.sample(pages, k) if k else []
            trail_titles = rng.choice(trail_title_lists) if (
                example_type == "curation" and trail_title_lists
            ) else []
            narratives = route_narratives(bundle, chosen)
            custom_id = f"{example_type}-{index:05d}"
            grounding_map[custom_id] = tuple(p.page_id for p in chosen)
            narrative_map[custom_id] = narratives
            requests.append(_request(custom_id, model, _prompt_for(
                example_type, chosen, bundle.profile, trail_titles, page_char_limit, narratives,
            )))

    # self: one narrated cluster per request; drawn last so the grounded
    # types above sample exactly as they did before this type existed.
    by_cluster: dict[int, list[PageRecord]] = {}
    for page in pages:
        cid = bundle.page_cluster.get(page.page_id)
        if cid is not None and cid in bundle.cluster_narratives:
            by_cluster.setdefault(cid, []).append(page)
    eligible = sorted(by_cluster)
    for index in range(counts.get("self", 0) if eligible else 0):
        cid = rng.choice(eligible)
        members = by_cluster[cid]
        chosen = rng.sample(members, min(PICKS_PER_TYPE["self"], len(members)))
        narratives = (bundle.cluster_narratives[cid],) + (
            (bundle.global_narrative,) if bundle.global_narrative else ()
        )
        custom_id = f"self-{index:05d}"
        grounding_map[custom_id] = tuple(p.page_id for p in chosen)
        narrative_map[custom_id] = narratives
        requests.append(_request(custom_id, model, _prompt_for(
            "self", chosen, bundle.profile, [], page_char_limit, narratives,
            label=bundle.cluster_labels.get(cid, "this area"),
        )))
    return requests, grounding_map, narrative_map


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
