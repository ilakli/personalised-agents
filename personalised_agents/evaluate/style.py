"""Scoring every arm's answers against the person's settled style axes.
`length` and `format` are counted from the text; `order`, `tone` and `caveats`
get a small Claude check per answer, batched and resumable like the judge."""

from __future__ import annotations

from typing import Callable, Iterable, Mapping, Sequence

from personalised_agents.claude_batch import NO_THINKING, parse_json_reply
from personalised_agents.evaluate.arms import Arm
from personalised_agents.evaluate.evalset import Evalset
from personalised_agents.taste.measure import measured_side
from personalised_agents.taste.pool import JUDGED, MEASURED, SIDES
from personalised_agents.taste.prompts import SIDE_BRIEF

STYLE_MAX_TOKENS = 64
STYLE_TEMPLATE = """An AI assistant gave this answer to a question.

<question>
{question}
</question>

<answer>
{answer}
</answer>

Which description fits the answer better?
1: It {first_brief}.
2: It {second_brief}.
Judge only this one property, not whether the answer is good. Use "unclear" when neither fits.

Reply with ONLY a JSON object: {{"side": "1" | "2" | "unclear"}}"""

StyleCheck = tuple[str, str, str, str]  # (item_id, arm_name, fingerprint, axis)


def _text(answers: Mapping[tuple[str, str], dict], item_id: str, arm: str) -> str:
    return (answers.get((item_id, arm)) or {}).get("text") or ""


def plan_style_checks(
    evalset: Evalset,
    answers: Mapping[tuple[str, str], dict],
    arms: Sequence[Arm],
    axes: Mapping[str, str],
    *,
    done: Iterable[StyleCheck] = frozenset(),
) -> list[StyleCheck]:
    finished = set(done)
    wanted = [axis for axis in JUDGED if axis in axes]
    checks: list[StyleCheck] = []
    for item in evalset.items:
        for arm in arms:
            if not _text(answers, item.id, arm.name).strip():
                continue
            for axis in wanted:
                key = (item.id, arm.name, arm.fingerprint, axis)
                if key not in finished:
                    checks.append(key)
    return checks


def build_style_batch(
    checks: Sequence[StyleCheck], evalset: Evalset,
    answers: Mapping[tuple[str, str], dict], *, model: str,
) -> tuple[list[dict], dict[str, dict]]:
    prompts = {item.id: item.prompt for item in evalset.items}
    requests: list[dict] = []
    meta: dict[str, dict] = {}
    for index, (item_id, arm, fingerprint, axis) in enumerate(checks):
        custom_id = f"s-{index:05d}"
        one, two = SIDES[axis]
        content = STYLE_TEMPLATE.format(
            question=prompts[item_id], answer=_text(answers, item_id, arm),
            first_brief=SIDE_BRIEF[one], second_brief=SIDE_BRIEF[two])
        requests.append({"custom_id": custom_id, "params": {
            "model": model, "max_tokens": STYLE_MAX_TOKENS, "thinking": NO_THINKING,
            "messages": [{"role": "user", "content": content}]}})
        meta[custom_id] = {"kind": "style", "evalset": evalset.sha256, "style_model": model,
                           "item": item_id, "arm": arm, "fingerprint": fingerprint, "axis": axis}
    return requests, meta


def parse_style(text: str, axis: str) -> str | None:
    payload = parse_json_reply(text)
    value = payload.get("side") if isinstance(payload, dict) else None
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        raise ValueError("side must be 1, 2 or unclear")
    side = str(value).strip().lower()
    if side == "unclear":
        return None
    if side not in ("1", "2"):
        raise ValueError(f"side must be 1, 2 or unclear, not {value!r}")
    return SIDES[axis][int(side) - 1]


def style_records(
    texts: Mapping[str, str], meta: Mapping[str, dict], *, now: Callable[[], str]
) -> list[dict]:
    records = []
    for custom_id, info in meta.items():
        if custom_id not in texts:
            continue  # errored or expired: re-planned on the next run
        try:
            side, invalid = parse_style(texts[custom_id], info["axis"]), False
        except ValueError:
            side, invalid = None, True
        records.append({**info, "side": side, "invalid": invalid, "created_at": now()})
    return records


def done_style(records: Iterable[dict], evalset_sha: str, style_model: str) -> set[StyleCheck]:
    return {
        (r["item"], r["arm"], r["fingerprint"], r["axis"]) for r in records
        if r.get("kind") == "style" and r.get("evalset") == evalset_sha
        and r.get("style_model") == style_model and not r.get("invalid")
    }


def pending_style(meta: Mapping[str, dict]) -> set[StyleCheck]:
    return {(i["item"], i["arm"], i["fingerprint"], i["axis"])
            for i in meta.values() if i.get("kind") == "style"}


def style_table(
    evalset: Evalset,
    answers: Mapping[tuple[str, str], dict],
    arms: Sequence[Arm],
    records: Iterable[dict],
    axes: Mapping[str, str],
    *,
    style_model: str,
    short_max_words: int,
) -> dict[str, dict[str, tuple[int, int]]]:
    scored_axes = [axis for axis in (*MEASURED, *JUDGED) if axis in axes]
    if not scored_axes:
        return {}
    latest: dict[StyleCheck, str | None] = {}
    for r in records:
        if (r.get("kind") == "style" and r.get("evalset") == evalset.sha256
                and r.get("style_model") == style_model and not r.get("invalid")):
            latest[(r["item"], r["arm"], r["fingerprint"], r["axis"])] = r.get("side")
    table: dict[str, dict[str, tuple[int, int]]] = {}
    for arm in arms:
        counts = {axis: [0, 0] for axis in scored_axes}
        for item in evalset.items:
            text = _text(answers, item.id, arm.name)
            if not text.strip():
                continue
            for axis in scored_axes:
                if axis in MEASURED:
                    side = measured_side(axis, text, short_max_words=short_max_words)
                else:
                    side = latest.get((item.id, arm.name, arm.fingerprint, axis))
                if side is None:
                    continue
                counts[axis][1] += 1
                counts[axis][0] += side == axes[axis]
        row = {axis: (m, n) for axis, (m, n) in counts.items()}
        row["all"] = (sum(m for m, _ in row.values()), sum(n for _, n in row.values()))
        table[arm.name] = row
    return table
