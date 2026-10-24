"""Which answers are missing, and getting them: one request per (item, arm)
without a current answer, sent one arm at a time in chunks and appended as
each chunk returns, so an interruption loses at most one chunk. Also the
contamination guard for the fine-tuned arm."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Callable, Iterable, Mapping, Sequence

from personalised_agents.evaluate.arms import Arm, messages_for, strip_think
from personalised_agents.evaluate.backends import Generator, GenRequest
from personalised_agents.evaluate.evalset import Evalset
from personalised_agents.evaluate.store import append_records


def answer_key(item_id: str, arm: str) -> str:
    return f"{item_id}|{arm}"


def request_seed(item_id: str) -> int:
    """One seed per item, shared by every vLLM arm. Base and fine-tuned then
    see identical inputs apart from the adapter, so an adapter that silently
    does nothing yields byte-identical answers — which the report flags."""
    return int(hashlib.sha256(item_id.encode("utf-8")).hexdigest()[:8], 16)


def current_answers(
    records: Iterable[dict], evalset_sha: str, arms: Sequence[Arm]
) -> dict[tuple[str, str], dict]:
    fingerprints = {arm.name: arm.fingerprint for arm in arms}
    out: dict[tuple[str, str], dict] = {}
    for record in records:
        if (
            record.get("evalset") == evalset_sha
            and isinstance(record.get("text"), str)
            and fingerprints.get(record.get("arm")) == record.get("fingerprint")
        ):
            out[(record["item"], record["arm"])] = record
    return out


def plan_generation(
    evalset: Evalset,
    arms: Sequence[Arm],
    existing: Mapping[tuple[str, str], dict],
    *,
    skip: Iterable[str] = frozenset(),
) -> dict[str, list[GenRequest]]:
    skipped = set(skip)
    plan: dict[str, list[GenRequest]] = {}
    for arm in arms:
        if arm.name in skipped:
            continue
        requests = [
            GenRequest(
                answer_key(item.id, arm.name),
                tuple(messages_for(arm, item.prompt)),
                request_seed(item.id),
                arm.adapter is not None,
            )
            for item in evalset.items
            if (item.id, arm.name) not in existing
        ]
        if requests:
            plan[arm.name] = requests
    return plan


def run_generation(
    plan: Mapping[str, list[GenRequest]],
    arms: Sequence[Arm],
    generators: Mapping[str, Generator],
    *,
    evalset_sha: str,
    answers_path: str | Path,
    chunk_size: int,
    now: Callable[[], str],
    out: Callable[[str], None] = print,
) -> dict[str, int]:
    """Generate and append; returns how many answers each arm still lacks."""
    by_name = {arm.name: arm for arm in arms}
    size = max(1, chunk_size)
    missing: dict[str, int] = {}
    for arm_name, requests in plan.items():
        arm = by_name[arm_name]
        generator = generators[arm.backend]
        saved = 0
        for start in range(0, len(requests), size):
            chunk = requests[start:start + size]
            try:
                results = generator.generate(chunk)
            except Exception as error:  # noqa: BLE001 — saved answers stay; a re-run resumes
                out(f"  {arm_name}: generation failed ({error}); {saved} answer(s) saved. "
                    "Re-run `evaluate` to resume.")
                break
            records = [
                {
                    "evalset": evalset_sha,
                    "item": result.key.split("|", 1)[0],
                    "arm": arm_name,
                    "fingerprint": arm.fingerprint,
                    "text": strip_think(result.text),
                    "truncated": result.truncated,
                    "created_at": now(),
                }
                for result in results
                if result.error is None
            ]
            append_records(answers_path, records)
            saved += len(records)
            errors = [result.error for result in results if result.error]
            if errors:
                out(f"  {arm_name}: {len(errors)} request(s) failed ({errors[0]}); "
                    "retried on the next run.")
            out(f"  {arm_name}: {saved}/{len(requests)} answers")
        if saved < len(requests):
            missing[arm_name] = len(requests) - saved
    return missing


def training_files(models_dir: str | Path, run_id: str) -> list[Path]:
    run_dir = Path(models_dir) / run_id
    return [p for p in (run_dir / "train.jsonl", run_dir / "validation.jsonl") if p.exists()]


def read_user_turns(paths: Iterable[Path]) -> list[str]:
    turns: list[str] = []
    for path in paths:
        for line in Path(path).read_text(encoding="utf-8").split("\n"):  # not splitlines(): see store.read_records
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            messages = row.get("messages", []) if isinstance(row, dict) else []
            for message in messages:
                if (isinstance(message, dict) and message.get("role") == "user"
                        and isinstance(message.get("content"), str)):
                    turns.append(message["content"])
    return turns


def contaminated_items(evalset: Evalset, user_turns: Sequence[str], threshold: float) -> set[str]:
    """Eval items whose question closely matches a question the fine-tune
    was trained on (TF-IDF cosine at or above the threshold)."""
    if not user_turns or not evalset.items:
        return set()
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import linear_kernel

    prompts = [item.prompt for item in evalset.items]
    try:
        matrix = TfidfVectorizer(stop_words="english").fit_transform(list(user_turns) + prompts)
    except ValueError:  # empty vocabulary
        return set()
    n_turns = len(user_turns)
    similarities = linear_kernel(matrix[n_turns:], matrix[:n_turns])
    return {item.id for item, row in zip(evalset.items, similarities) if row.max() >= threshold}
