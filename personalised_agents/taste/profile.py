"""The style profile: settled axes written as short sentences, reviewed by the person, then used."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from personalised_agents.curate.store import Decision, item_id
from personalised_agents.evaluate.store import load_state, save_state
from personalised_agents.taste.narrowing import axis_states
from personalised_agents.taste.pool import AXES, Pair, TastePaths

SENTENCES = {
    "short": "Keep answers short — under about {n} words — unless asked for depth.",
    "detailed": "Give thorough answers: cover the reasoning and the alternatives, not just the conclusion.",
    "prose": "Write in plain paragraphs: no headings, bullet lists, bold or tables unless asked.",
    "structured": "Structure answers with markdown: short headings or bold labels, and lists.",
    "answer_first": "Lead with the answer or recommendation in the first sentence; reasons after.",
    "reasons_first": "Walk through the considerations first and end with the recommendation.",
    "blunt": "Be direct: state the recommendation flatly, without softeners, praise or 'it depends'.",
    "cushioned": "Be warm and tactful: acknowledge the difficulty and soften hard recommendations.",
    "none": "Skip caveats and disclaimers unless one would change the decision.",
    "included": "Name the main caveats: the conditions under which the recommendation would change.",
}
NO_PREFERENCE = "No strong preferences about answer style."


@dataclass(frozen=True)
class StyleProfile:
    profile_id: str
    axes: dict[str, str]
    text: str


def derive_profile(pool: Sequence[Pair], verdicts: Mapping[str, str], *, short_max_words: int) -> StyleProfile | None:
    if not pool:
        return None
    states = axis_states(pool, verdicts)
    axes = {axis: states[axis] for axis, _, _ in AXES if states.get(axis) not in (None, "open", "capped")}
    lines = [f"- {SENTENCES[side].format(n=short_max_words)}" for side in axes.values()]
    return StyleProfile(item_id({"type": "style", "axes": axes}), axes, "\n".join(lines) or NO_PREFERENCE)


def write_profile(profile: StyleProfile, path: str | Path) -> None:
    save_state(path, {"profile_id": profile.profile_id, "axes": profile.axes, "text": profile.text})


def read_profile(path: str | Path) -> StyleProfile | None:
    if not Path(path).exists():
        return None
    data = load_state(path)
    return StyleProfile(data["profile_id"], dict(data["axes"]), data["text"])


def _reviewed(paths: TastePaths, decisions: Mapping[str, Decision]) -> tuple[StyleProfile, Decision] | None:
    profile = read_profile(paths.profile)
    if profile is None:
        return None
    decision = decisions.get(profile.profile_id)
    if decision is None or decision.mode != "style" or decision.verdict not in ("keep", "edit"):
        return None
    return profile, decision


def effective_style(paths: TastePaths, decisions: Mapping[str, Decision]) -> StyleProfile | None:
    found = _reviewed(paths, decisions)
    if found is None:
        return None
    profile, decision = found
    if decision.verdict == "edit":
        return StyleProfile(profile.profile_id, profile.axes, (decision.payload or {})["text"])
    return profile


def style_reviewed_at(paths: TastePaths, decisions: Mapping[str, Decision]) -> float | None:
    found = _reviewed(paths, decisions)
    return None if found is None else datetime.fromisoformat(found[1].ts).timestamp()


def holdout_check(
    pool: Sequence[Pair], verdicts: Mapping[str, str], axes: Mapping[str, str]
) -> tuple[int, int, int]:
    predicted = counted = left_out = 0
    for pair in pool:
        verdict = verdicts.get(pair.pair_id)
        if not pair.holdout or verdict is None:
            continue
        if verdict == "neither" or pair.axis not in axes:
            left_out += 1
            continue
        counted += 1
        predicted += pair.chosen_side(verdict) == axes[pair.axis]
    return predicted, counted, left_out


def taste_preferences(pool: Sequence[Pair], decisions: Mapping[str, Decision]) -> list[dict]:
    rows = []
    for pair in pool:
        decision = decisions.get(pair.pair_id)
        if pair.holdout or decision is None or decision.mode != "taste":
            continue
        if decision.verdict == "a":
            chosen, rejected = pair.a_text, pair.b_text
        elif decision.verdict == "b":
            chosen, rejected = pair.b_text, pair.a_text
        elif decision.verdict == "neither":
            payload = decision.payload or {}
            chosen = payload["text"]
            rejected = pair.a_text if payload.get("base") == "a" else pair.b_text
        else:
            continue
        rows.append({"prompt": [{"role": "user", "content": pair.question}], "chosen": chosen,
                     "rejected": rejected, "reason": f"taste:{pair.axis}"})
    return rows
