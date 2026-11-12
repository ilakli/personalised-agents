"""Claude requests that write answer pairs, and the checks that keep them clean."""

import random
from collections.abc import Mapping, Sequence

from personalised_agents.claude_batch import NO_THINKING, parse_json_reply
from personalised_agents.config import EvaluateConfig
from personalised_agents.taste.measure import markup_count, word_count
from personalised_agents.taste.pool import AXES, SIDES, Pair, pair_id

SIDE_BRIEF = {
    "short": "at most 80 words",
    "detailed": "at least 200 words, covering the reasoning and the alternatives",
    "prose": "plain paragraphs only: no headings, no bullet or numbered lists, no bold, no tables",
    "structured": "organised with markdown: a heading or bold labels, and a bulleted or numbered list with at least three items",
    "answer_first": "opens with the recommendation in its first sentence, then gives the reasons",
    "reasons_first": "walks through the considerations first and gives the recommendation only in its last sentence",
    "blunt": "direct and unhedged: states the recommendation flatly, with no softeners, no compliments and no 'it depends'",
    "cushioned": "warm and tactful: acknowledges the difficulty, softens the recommendation, encouraging in tone",
    "none": "gives the recommendation with no caveats, disclaimers or suggestions to consult anyone",
    "included": "adds two or three caveats: conditions under which the recommendation would change",
}

PAIR_PROMPT = """Write one question and two answers to it, for a study of how people like to be answered.

The question: a user {ask}. It names no real person and needs no private information to answer.

The two answers give the SAME recommendation with the same facts. They differ in exactly one way:
- "first" is {first_brief}.
- "second" is {second_brief}.
{hold} Neither answer mentions this exercise.

Reply with ONLY a JSON object: {{"question": "...", "first": "...", "second": "..."}}"""

_PLAIN = "Both answers are plain paragraphs: no headings, lists, bold or tables."
_WORDS = "Both answers are between 90 and 150 words."
_HOLD = {"length": _PLAIN, "format": _WORDS}
_SHAPES = ("advice", "decision", "general")
_ASK = {
    "advice": "asks for a pick, a ranking or what to try next in the area '{topic}'",
    "decision": "asks for help deciding or planning something in the area '{topic}'",
    "general": "asks a practical everyday question that anyone might ask",
}


def build_pool_requests(labels: Sequence[str], *, per_axis: int, model: str) -> tuple[list[dict], dict[str, dict]]:
    requests, meta = [], {}
    for axis, one, two in AXES:
        hold = _HOLD.get(axis, f"{_PLAIN} {_WORDS}")
        for index in range(per_axis):
            shape = _SHAPES[index % 3]
            topic = labels[index % len(labels)] if shape != "general" else None
            prompt = PAIR_PROMPT.format(
                ask=_ASK[shape].format(topic=topic), first_brief=SIDE_BRIEF[one],
                second_brief=SIDE_BRIEF[two], hold=hold)
            custom_id = f"{axis}-{index:03d}"
            requests.append({"custom_id": custom_id, "params": {
                "model": model, "max_tokens": 2048, "thinking": NO_THINKING,
                "messages": [{"role": "user", "content": prompt}]}})
            meta[custom_id] = {"axis": axis, "shape": shape, "topic": topic}
    return requests, meta


def parse_pair(text: str) -> tuple[str, str, str]:
    data = parse_json_reply(text)
    if not isinstance(data, dict):
        raise ValueError("reply is not a JSON object")
    values = []
    for key in ("question", "first", "second"):
        value = data.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"missing {key}")
        values.append(value.strip())
    return values[0], values[1], values[2]


def check_pair(axis: str, first: str, second: str, *, short_max_words: int) -> str | None:
    if not first.strip() or not second.strip() or first == second:
        return "bad-shape"
    w1, w2 = word_count(first), word_count(second)
    m1, m2 = markup_count(first), markup_count(second)
    ratio = max(w1, w2) / max(1, min(w1, w2))
    if axis == "length":
        if m1 or m2:
            return "format-confound"
        if not (w1 <= short_max_words < w2 and w2 >= 2 * w1):
            return "length-not-separated"
    elif axis == "format":
        if not (m1 == 0 and m2 >= 3):
            return "format-not-separated"
        if ratio > 2:
            return "length-confound"
    else:
        if m1 or m2:
            return "format-confound"
        if ratio > 2:
            return "length-confound"
    return None


def assemble_pool(texts: Mapping[str, str], meta: Mapping[str, dict], *, narrow_per_axis: int,
                  holdout_per_axis: int, short_max_words: int, seed: int) -> tuple[list[Pair], list[dict]]:
    kept: dict[str, list[tuple[str, str, str, str]]] = {axis: [] for axis, _, _ in AXES}
    rejects = []
    quota = narrow_per_axis + holdout_per_axis
    for custom_id in sorted(meta):
        axis = meta[custom_id]["axis"]
        if len(kept[axis]) >= quota:
            continue
        try:
            question, first, second = parse_pair(texts[custom_id])
        except (KeyError, ValueError):
            rejects.append({"custom_id": custom_id, "reason": "bad-reply"})
            continue
        reason = check_pair(axis, first, second, short_max_words=short_max_words)
        if reason:
            rejects.append({"custom_id": custom_id, "reason": reason})
            continue
        kept[axis].append((custom_id, question, first, second))

    pool = []
    for axis, one, two in AXES:
        rows = kept[axis]
        n_holdout = min(holdout_per_axis, len(rows) // 5)
        for position, (custom_id, question, first, second) in enumerate(rows):
            if random.Random(f"{seed}:{custom_id}").random() < 0.5:
                a_side, a_text, b_side, b_text = two, second, one, first
            else:
                a_side, a_text, b_side, b_text = one, first, two, second
            pool.append(Pair(pair_id(axis, question, a_text, b_text), axis, question,
                             a_side, a_text, b_side, b_text, position >= len(rows) - n_holdout and n_holdout > 0))
    return pool, rejects


def estimate_pool(n_requests: int, config: EvaluateConfig) -> float:
    return n_requests * (400 * config.claude_price_in_per_m + 700 * config.claude_price_out_per_m) / 1e6 * 0.5
