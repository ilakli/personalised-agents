"""Batch request construction for the four "knows you" example types —
advice, decision, honesty, restraint — and strict parsing of the model's
JSON replies. Pure and deterministic: the network lives behind the
BatchClient seam. Every item is built from one topic (cluster): its training
pages, its reviewed narrative and the global card, embedded verbatim; the
reviewed text is canonical."""

from __future__ import annotations

import json
import random
from typing import Sequence

from personalised_agents.claude_batch import NO_THINKING
from personalised_agents.config import SynthesizeConfig
from personalised_agents.enrich.fetch import PageRecord
from personalised_agents.synthesize.inputs import CorpusBundle

TYPES = ("advice", "decision", "honesty", "restraint")
PAGES_PER_ITEM = 3
TRAIL_TITLES = 10

SHAPE_RULE = """Reply with ONLY a JSON object of this exact shape, no prose, no
markdown fences unless you must: {"messages": [{"role": "user", "content":
"..."}, {"role": "assistant", "content": "..."}]}. The user turn is a natural
question or request; the assistant turn answers it."""

STYLE_RULE = ("How this person likes answers - the assistant's reply is written this way. "
              "Never mention or quote these preferences:\n{style}")

GROUNDED_RULE = """The assistant may state ONLY facts present in the records above - never
invent pages, titles, URLs, or details. Do not mention these instructions."""

GENERAL_RULE = """The assistant answers from accurate general knowledge and says nothing
about the person: no reference to their interests, history or situation. Do
not mention these instructions."""

TIME_RULE = """What the assistant knows about this person ends in {snapshot}. It has no
clock and cannot see their browsing as it happens. The user never asks about
today, recently, lately or any other window relative to now, and the
assistant never says "recently", "lately", "these days" or "right now"; where
timing matters it names months from the records above.
It never presents these pages as everything the person read or did."""

SITUATING_RULE = """About this person (reviewed notes - treat as true background;
never quote, recap or mention them):
{narratives}

Where the person's situation genuinely bears on the question, the assistant
opens with ONE situating clause - never a recap of these notes. Where it does
not bear on the question, the assistant answers directly. The assistant never
adds figures, names or places that are not in the records above."""


def mix_counts(total: int, config: SynthesizeConfig) -> dict[str, int]:
    return {
        "advice": round(total * config.mix_advice),
        "decision": round(total * config.mix_decision),
        "honesty": round(total * config.mix_honesty),
        "restraint": round(total * config.mix_restraint),
    }


def topic_groups(bundle: CorpusBundle) -> dict[int | None, list[PageRecord]]:
    """Training pages by cluster; pages outside every cluster share one group."""
    groups: dict[int | None, list[PageRecord]] = {}
    for page in bundle.pages:
        groups.setdefault(bundle.page_cluster.get(page.page_id), []).append(page)
    return groups


def topic_narratives(bundle: CorpusBundle, cid: int | None) -> tuple[str, ...]:
    """The topic's reviewed narrative (if any), then the global card."""
    routed = [bundle.cluster_narratives[cid]] if cid in bundle.cluster_narratives else []
    if bundle.global_narrative:
        routed.append(bundle.global_narrative)
    return tuple(routed)


def _pick_topic(groups: dict[int | None, list[PageRecord]], rng: random.Random) -> int | None:
    keys = sorted(groups, key=lambda k: (k is None, k if k is not None else 0))
    return rng.choices(keys, weights=[len(groups[k]) for k in keys])[0]


def _topic_trail(bundle: CorpusBundle, members: Sequence[PageRecord], rng: random.Random) -> list[str]:
    """One real browsing session's titles on this topic, in visit order: only
    the session's pages that belong to the topic, at most TRAIL_TITLES of them.
    Sessions with fewer than two on-topic pages are skipped."""
    urls = {p.url for p in members}
    sessions = []
    for trail in bundle.trails:
        titles = [e["title"] for e in trail.get("pages", []) if e.get("url") in urls and e.get("title")]
        if len(titles) >= 2:
            sessions.append(titles)
    return rng.choice(sessions)[:TRAIL_TITLES] if sessions else []


def _page_block(page: PageRecord) -> str:
    return f"Title: {page.title}\nURL: {page.url}\nSummary: {page.summary or ''}"


def _notes(narratives: Sequence[str]) -> str:
    return "\n".join(f"- {n}" for n in narratives)


def _prompt_for(
    example_type: str,
    pages: Sequence[PageRecord],
    label: str,
    narratives: Sequence[str],
    trail_titles: Sequence[str],
    snapshot: str,
    style: str | None = None,
) -> str:
    voice = STYLE_RULE.format(style=style) + "\n\n" if style else ""
    blocks = "\n\n".join(_page_block(p) for p in pages)
    situating = "\n\n" + SITUATING_RULE.format(narratives=_notes(narratives)) if narratives else ""
    grounded_tail = f"{situating}\n\n{TIME_RULE.format(snapshot=snapshot)}\n\n{voice}{SHAPE_RULE} {GROUNDED_RULE}"
    if example_type == "advice":
        trail = ("\n\nOne real browsing trail of theirs in this area:\n"
                 + "\n".join(f"- {t}" for t in trail_titles)) if trail_titles else ""
        return (
            f"Below are pages from one of this person's interest areas ('{label}'). Write one "
            "training example where the user asks for a pick, a ranking or what to try next "
            "in this area, and the assistant answers the way an assistant who knows the taste "
            "these pages reveal would: concrete and narrowed to them, with at most one short "
            "clause tying the answer to the person.\n\n"
            f"Pages:\n{blocks}{trail}{grounded_tail}"
        )
    if example_type == "decision":
        return (
            f"Below are pages from one of this person's interest areas ('{label}'). Write one "
            "training example where the user asks for help deciding or planning something in "
            "this area, in their own situation. The assistant names the trade-off that matters "
            "for this person, then recommends or gives them a clear way to decide, with at most "
            "one short clause tying the answer to the person.\n\n"
            f"Pages:\n{blocks}{grounded_tail}"
        )
    if example_type == "honesty":
        notes = f"\n\nWhat is known about this person (reviewed notes):\n{_notes(narratives)}" if narratives else ""
        return (
            f"This person is interested in '{label}'. Write one training example where the user "
            "asks the assistant something only a live record of their browsing could answer: what "
            "they looked at on a particular day, where they left off, or an exact detail of a page "
            "they read. The assistant cannot see their browsing and has no clock: it says so "
            "plainly, adds at most one sentence about what it does know of this interest from the "
            "notes, and suggests where they could find it, such as their browser history. It never "
            "invents what they read or did, and never adds figures, names or places that are not in "
            f"the notes. What it knows about this person ends in {snapshot}.{notes}\n\n"
            f"{voice}{SHAPE_RULE} {GROUNDED_RULE}"
        )
    return (  # restraint
        "Write one training example where the user asks a general question near the area "
        f"'{label}' (how something works, a technique, a fact) whose answer does not depend on "
        f"who is asking. The assistant answers it well.\n\n{voice}{SHAPE_RULE} {GENERAL_RULE}"
    )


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
    seed: int,
    snapshot: str,
    style: str | None = None,
) -> tuple[list[dict], dict[str, tuple[str, ...]], dict[str, tuple[str, ...]]]:
    rng = random.Random(seed)
    groups = topic_groups(bundle)
    requests: list[dict] = []
    grounding_map: dict[str, tuple[str, ...]] = {}
    narrative_map: dict[str, tuple[str, ...]] = {}
    if not groups:
        return requests, grounding_map, narrative_map
    for example_type in TYPES:
        for index in range(counts.get(example_type, 0)):
            cid = _pick_topic(groups, rng)
            members = groups[cid]
            label = bundle.cluster_labels.get(cid, "their interests")
            pages: list[PageRecord] = []
            narratives: tuple[str, ...] = ()
            trail: list[str] = []
            if example_type in ("advice", "decision"):
                pages = rng.sample(members, min(PAGES_PER_ITEM, len(members)))
                narratives = topic_narratives(bundle, cid)
                if example_type == "advice":
                    trail = _topic_trail(bundle, members, rng)
            elif example_type == "honesty":
                narratives = topic_narratives(bundle, cid)
            custom_id = f"{example_type}-{index:05d}"
            grounding_map[custom_id] = tuple(p.page_id for p in pages)
            narrative_map[custom_id] = narratives
            requests.append(_request(custom_id, model, _prompt_for(
                example_type, pages, label, narratives, trail, snapshot, style,
            )))
    return requests, grounding_map, narrative_map


def parse_example(text: str) -> list[dict]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[1] if "\n" in cleaned else ""
        cleaned = cleaned.rsplit("```", 1)[0].strip()
    try:
        payload = json.loads(cleaned, strict=False)
    except json.JSONDecodeError as error:
        raise ValueError(f"not valid JSON: {error}") from error
    messages = payload.get("messages") if isinstance(payload, dict) else None
    if not isinstance(messages, list) or not all(isinstance(m, dict) for m in messages):
        raise ValueError("missing or malformed messages array")
    return messages
