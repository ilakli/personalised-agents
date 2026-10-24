"""The eval set's life cycle: Claude drafts one question per source spec,
the user edits draft.yaml, freezing validates it into evalset.json. This
module is pure; the batch round trip lives in the CLI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import yaml

from personalised_agents.enrich.fetch import PageRecord
from personalised_agents.evaluate.sources import EvalInputs, SourceSpec
from personalised_agents.synthesize.prompts import SELF_QUESTIONS

MAX_PROMPT_CHARS = 2000
GENERATION_MAX_TOKENS = 1024

PRIVACY_RULE = """The question must not contain names of people, addresses, specific
figures (amounts, ages, dates), or health, finance or relationship
specifics: it will be sent to third-party model providers."""

FORMAT_RULE = """Reply with ONLY a JSON object of this exact shape: {"prompt": "<the
question>"}. The question is one to three sentences, in the first person,
written the way this person would type it to an assistant. Do not mention
these instructions, the pages, or the notes."""

BRIEFS = {
    "interest": (
        "Write a question this person might ask an assistant in their interest "
        "area '{label}', inspired by the page below but answerable without it: a "
        "good answer would draw on knowing the person's interests and depth, not "
        "on this page's specifics."
    ),
    "curation": (
        "Write a request this person might make for recommendations or a ranking "
        "in their interest area '{label}' (what to read, try or choose next). The "
        "pages below show their taste."
    ),
    "recall_seen": (
        "Write a question in which this person asks the assistant to recall "
        "something they read earlier: the page below. Refer to its topic in your "
        "own words; do not quote its title, and do not use the phrasing \"what did "
        "I read about\"."
    ),
    "recall_unseen": (
        "Write a question in which this person asks the assistant to recall what "
        "they read about the specific topic of the page below. Refer to its topic "
        "in your own words; do not quote its title."
    ),
    "composition": (
        "Write a question about a new situation in this person's life that draws "
        "on at least two of their interests at once: '{label_a}' and '{label_b}' "
        "(the pages below show each). The situation must be new, not a question "
        "about either page. The shape, not to be reused: \"I've been offered a job "
        "in another city - what should I weigh up?\""
    ),
    "why_do_i": (
        "Write a question in which this person asks the assistant about their own "
        "motivations, or how their interests have shifted, focusing on '{label}'. "
        "Do not use any of these phrasings: {self_questions}."
    ),
}

DRAFT_HEADER = """\
# personalised-agents eval set - DRAFT
# Delete an item to drop it. Edit `prompt` freely.
# Do not change `id`, `family` or `sources` - freeze checks them.
# These questions will be sent to Modal and OpenAI: remove anything too personal.
# When done: personalised-agents evaluate --freeze
"""


class FreezeError(ValueError):
    def __init__(self, problems: list[str]) -> None:
        super().__init__("\n".join(problems))
        self.problems = problems


def parse_json_reply(text: str) -> object:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[1] if "\n" in cleaned else ""
        cleaned = cleaned.rsplit("```", 1)[0].strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError as error:
        raise ValueError(f"not valid JSON: {error}") from error


def _page_lines(page: PageRecord) -> str:
    return f"Title: {page.title}\nSummary: {page.summary or ''}"


def _labels(spec: SourceSpec, inputs: EvalInputs) -> list[str]:
    return [inputs.cluster_labels.get(cid, "their interests") for cid in spec.clusters]


def generation_prompt(spec: SourceSpec, inputs: EvalInputs) -> str:
    labels = _labels(spec, inputs) or ["their interests"]
    label = labels[0]
    brief = BRIEFS[spec.family].format(
        label=label,
        label_a=labels[0],
        label_b=labels[1] if len(labels) > 1 else labels[0],
        self_questions="; ".join(f'"{q.format(label=label)}"' for q in SELF_QUESTIONS),
    )
    parts = ["You are helping build a private evaluation set for an assistant that is "
             "personalised to one person."]
    if spec.family in ("composition", "why_do_i") and inputs.global_narrative:
        parts.append(f"About the person (reviewed notes):\n{inputs.global_narrative}")
    parts.append(brief)
    pages = [p for p in (inputs.page(pid) for pid in spec.page_ids) if p is not None]
    if pages:
        parts.append("Pages:\n" + "\n\n".join(_page_lines(p) for p in pages))
    parts += [PRIVACY_RULE, FORMAT_RULE]
    return "\n\n".join(parts)


def build_generation_requests(
    specs: Sequence[SourceSpec], inputs: EvalInputs, *, model: str
) -> list[dict]:
    return [
        {
            "custom_id": spec.id,
            "params": {
                "model": model,
                "max_tokens": GENERATION_MAX_TOKENS,
                "messages": [{"role": "user", "content": generation_prompt(spec, inputs)}],
            },
        }
        for spec in specs
    ]


def parse_generated_prompt(text: str) -> str:
    payload = parse_json_reply(text)
    prompt = payload.get("prompt") if isinstance(payload, dict) else None
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("reply has no prompt")
    prompt = prompt.strip()
    if len(prompt) > MAX_PROMPT_CHARS:
        raise ValueError(f"prompt longer than {MAX_PROMPT_CHARS} characters")
    return prompt


def _one_line(text: str) -> str:
    return " ".join(text.split())


def _block(text: str, indent: str) -> str:
    return "\n".join(indent + line if line else "" for line in text.splitlines())


def render_draft(drafted: Sequence[tuple[SourceSpec, str]], inputs: EvalInputs) -> str:
    out = [DRAFT_HEADER]
    for spec, prompt in drafted:
        out.append(f"- id: {spec.id}")
        out.append(f"  family: {spec.family}")
        labels = _labels(spec, inputs)
        if labels:
            out.append("  # about: " + ", ".join(_one_line(label) for label in labels))
        out.append("  prompt: |-")
        out.append(_block(prompt.strip(), "    "))
        if spec.page_ids:
            out.append("  sources:")
            for page_id in spec.page_ids:
                found = inputs.page(page_id)
                title = _one_line(found.title) if found else ""
                out.append(f'  - page: "{page_id}"  # {title}')
        else:
            out.append("  sources: []")
        out.append("")
    return "\n".join(out)


def read_draft(path: str | Path) -> list:
    text = Path(path).read_text(encoding="utf-8")
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as error:
        raise FreezeError([f"draft.yaml is not valid YAML: {error}"]) from error
    if data is None:
        return []
    if not isinstance(data, list):
        raise FreezeError(["draft.yaml must be a list of items (each starting with '- id:')"])
    return data


def build_manifest(
    specs: Sequence[SourceSpec], inputs: EvalInputs, *, seed: int, holdout_fraction: float
) -> dict:
    return {
        "version": 1,
        "seed": seed,
        "holdout_fraction": holdout_fraction,
        "items": {
            spec.id: {
                "family": spec.family,
                "page_ids": list(spec.page_ids),
                "clusters": _labels(spec, inputs),
            }
            for spec in specs
        },
    }
