"""Prompt construction and strict parsing for intent narratives. Pure; the
network lives behind the BatchClient seam. The wording here is contract-
tested — change the tests when you change the prompts."""

from __future__ import annotations

import json
import re
from typing import Sequence

from personalised_agents.claude_batch import NO_THINKING

REPLY_SHAPE = (
    'Reply with ONLY a JSON object of this exact shape, no prose, no markdown '
    'fences unless you must: {"active": true, "since": "2026-03", "stage": '
    '"evaluating", "narrative": "...", "evidence_tags": ["...", "..."]}. '
    'Inside the strings never use double quotes (write titles in single quotes), '
    'so the JSON stays valid.'
)

CLUSTER_PROMPT = """You are writing a short, grounded note about WHY a person
reads one cluster of web pages, for their own private records. The evidence
about the cluster is below as JSON.

Rules:
- 3 to 6 sentences, second person ("You ..."), plain prose.
- Every sentence ends with one evidence tag in square brackets, for example
  "[repeat visits: 231]", "[trail: Guide 7 > Other]" or "[rising since
  2026-03]". A tag is a short phrase you derived from the evidence, and every
  tag you use must also appear in "evidence_tags".
- Numbers: use only counts and dates that appear in the evidence (visit
  counts, dwell in seconds/minutes/hours, page counts, first/last seen dates,
  months). Never write prices, addresses, phone numbers, or any figure that is
  not in the evidence.
- Confine yourself to interests, goals, stage, constraints and taste. Never
  infer health, finances, relationships, identity or exact location. Never
  name people.
- "stage" is exactly one of: exploring, evaluating, deciding, maintaining, dormant.
- "since" is the month the interest appears to have started, formatted
  YYYY-MM, taken from the evidence dates.
- "active" is whether the interest is live now (false when the trend is
  fading and the last visit is old).

{reply_shape}

Evidence:
{evidence}"""

GLOBAL_PROMPT = """Below are reviewed notes about why a person reads each of
their browsing-interest clusters. Write a synthesis, in second person, of what
this person is up to right now: tie the active clusters together, say what
stage things are at, and what seems to matter to them.

Rules:
- 3 to 5 sentences, plain prose.
- Every sentence ends with one evidence tag in square brackets, copied
  verbatim from a tag in the notes; list every tag you use in "evidence_tags".
- Numbers only as they appear in the notes. Never add prices, addresses,
  names, or figures the notes do not contain.
- Confine yourself to interests, goals, stage, constraints and taste.
- "stage" is exactly one of: exploring, evaluating, deciding, maintaining, dormant
  (the dominant stage across active clusters); "since" is the earliest
  YYYY-MM among the active notes; "active" is true.

{reply_shape}

Notes:
{notes}"""

REQUIRED_KEYS = ("active", "since", "stage", "narrative", "evidence_tags")


def build_cluster_requests(bundles: Sequence[dict], *, model: str) -> list[dict]:
    requests = []
    for bundle in bundles:
        content = CLUSTER_PROMPT.format(
            reply_shape=REPLY_SHAPE,
            evidence=json.dumps(bundle, ensure_ascii=False, indent=1),
        )
        requests.append(
            {
                "custom_id": f"intent-cluster-{bundle['cluster_id']}",
                "params": {
                    "model": model,
                    "max_tokens": 1024,
                    "thinking": NO_THINKING,
                    "messages": [{"role": "user", "content": content}],
                },
            }
        )
    return requests


def build_global_request(narratives: Sequence[str], *, model: str) -> dict:
    notes = "\n".join(f"{i}. {text}" for i, text in enumerate(narratives, start=1))
    return {
        "custom_id": "intent-global",
        "params": {
            "model": model,
            "max_tokens": 1024,
            "thinking": NO_THINKING,
            "messages": [
                {"role": "user", "content": GLOBAL_PROMPT.format(reply_shape=REPLY_SHAPE, notes=notes)}
            ],
        },
    }


def parse_intent_reply(text: str) -> dict:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[1] if "\n" in cleaned else ""
        cleaned = cleaned.rsplit("```", 1)[0].strip()
    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError as error:
        raise ValueError(f"not valid JSON: {error}") from error
    if not isinstance(payload, dict):
        raise ValueError("reply is not a JSON object")
    missing = [key for key in REQUIRED_KEYS if key not in payload]
    if missing:
        raise ValueError(f"missing keys: {', '.join(missing)}")
    fields = {key: payload[key] for key in REQUIRED_KEYS}
    # Models sometimes write the month as a full date ("2025-04-26"); keep the month.
    if isinstance(fields["since"], str):
        fields["since"] = re.sub(r"^(\d{4}-\d{2})-\d{2}\b.*$", r"\1", fields["since"].strip())
    return fields
