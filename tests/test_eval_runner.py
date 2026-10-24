import json
from pathlib import Path

import pytest

from personalised_agents.config import EvaluateConfig
from personalised_agents.evaluate.arms import OPENAI, VLLM, AdapterInfo, build_arms
from personalised_agents.evaluate.backends import GenResult
from personalised_agents.evaluate.runner import (
    answer_key,
    contaminated_items,
    current_answers,
    plan_generation,
    read_user_turns,
    request_seed,
    run_generation,
    training_files,
)
from personalised_agents.evaluate.store import read_records
from tests.eval_fakes import FakeGenerator, make_evalset

EVALSET = make_evalset([
    ("interest-00", "interest", "How should I lay out a small vegetable bed?", []),
    ("interest-01", "interest", "Which saddle suits long commutes?", []),
    ("why_do_i-00", "why_do_i", "Why do I keep circling back to typefaces?", []),
])
ARMS = build_arms(EvaluateConfig(), cheatsheet="sheet",
                  adapter=AdapterInfo("run-1", Path("/x"), "a" * 64))
NAMED = {arm.name: arm for arm in ARMS}


def record(item, arm, fingerprint=None, text="old"):
    return {"evalset": EVALSET.sha256, "item": item, "arm": arm,
            "fingerprint": fingerprint or NAMED[arm].fingerprint, "text": text}


def test_current_answers_keep_only_this_evalset_and_fingerprint():
    records = [
        record("interest-00", "base"),
        record("interest-01", "base", fingerprint="stale"),
        {**record("why_do_i-00", "base"), "evalset": "other"},
        {"evalset": EVALSET.sha256, "item": "x", "arm": "base"},
    ]
    assert set(current_answers(records, EVALSET.sha256, ARMS)) == {("interest-00", "base")}


def test_plan_requests_only_missing_answers_in_arm_order():
    existing = current_answers([record("interest-00", "base")], EVALSET.sha256, ARMS)
    plan = plan_generation(EVALSET, ARMS, existing, skip={"gpt"})
    assert list(plan) == ["base", "finetuned", "cheatsheet"]
    assert [r.key for r in plan["base"]] == ["interest-01|base", "why_do_i-00|base"]
    assert all(r.adapter for r in plan["finetuned"])
    assert not any(r.adapter for r in plan["cheatsheet"])
    assert plan["cheatsheet"][0].messages[0] == {"role": "system", "content": "sheet"}


def test_every_vllm_arm_gets_the_same_seed_for_an_item():
    plan = plan_generation(EVALSET, ARMS, {})
    seeds = {arm: {r.key.split("|")[0]: r.seed for r in plan[arm]} for arm in ("base", "finetuned", "cheatsheet")}
    assert seeds["base"] == seeds["finetuned"] == seeds["cheatsheet"]
    assert request_seed("interest-00") != request_seed("interest-01")


def run(plan, generators, tmp_path, chunk_size=2, out=None):
    lines = [] if out is None else out
    missing = run_generation(
        plan, ARMS, generators, evalset_sha=EVALSET.sha256, answers_path=tmp_path / "answers.jsonl",
        chunk_size=chunk_size, now=lambda: "2026-10-23T00:00:00Z", out=lines.append,
    )
    return missing, read_records(tmp_path / "answers.jsonl"), lines


def test_generation_appends_one_record_per_answer_in_chunks(tmp_path):
    vllm = FakeGenerator("vllm")
    plan = plan_generation(EVALSET, ARMS, {}, skip={"gpt"})
    missing, records, _ = run(plan, {VLLM: vllm}, tmp_path)
    assert missing == {}
    assert len(vllm.calls) == 6  # three arms x two chunks (2 + 1)
    assert len(records) == 9
    first = records[0]
    assert first == {
        "evalset": EVALSET.sha256, "item": "interest-00", "arm": "base",
        "fingerprint": NAMED["base"].fingerprint,
        "text": "vllm answer to How should I lay out a small vegetable bed?",
        "truncated": False, "created_at": "2026-10-23T00:00:00Z",
    }
    finetuned = [r for r in records if r["arm"] == "finetuned"]
    assert finetuned[0]["text"].startswith("vllm+lora answer")


class Thinker(FakeGenerator):
    def generate(self, requests):
        return [GenResult(r.key, "<think>\n\n</think>\n\nClean.", False) for r in requests]


def test_think_blocks_are_stripped_before_storage(tmp_path):
    plan = plan_generation(EVALSET, ARMS, {}, skip={"gpt", "finetuned", "cheatsheet"})
    _, records, _ = run(plan, {VLLM: Thinker()}, tmp_path)
    assert {r["text"] for r in records} == {"Clean."}


def test_a_failed_chunk_keeps_what_was_saved(tmp_path):
    plan = plan_generation(EVALSET, ARMS, {}, skip={"gpt", "finetuned", "cheatsheet"})
    missing, records, lines = run(plan, {VLLM: FakeGenerator(fail_on_call=2)}, tmp_path)
    assert len(records) == 2
    assert missing == {"base": 1}
    assert any("generation failed (container crashed)" in line for line in lines)


def test_an_interruption_keeps_finished_chunks(tmp_path):
    plan = plan_generation(EVALSET, ARMS, {}, skip={"gpt", "finetuned", "cheatsheet"})
    with pytest.raises(KeyboardInterrupt):
        run(plan, {VLLM: FakeGenerator(interrupt_on_call=2)}, tmp_path)
    assert len(read_records(tmp_path / "answers.jsonl")) == 2


def test_failed_requests_are_not_stored_and_count_as_missing(tmp_path):
    plan = plan_generation(EVALSET, ARMS, {}, skip={"base", "finetuned", "cheatsheet"})
    gpt = FakeGenerator("gpt", errors={answer_key("interest-01", "gpt")})
    missing, records, lines = run(plan, {OPENAI: gpt}, tmp_path, chunk_size=10)
    assert {r["item"] for r in records} == {"interest-00", "why_do_i-00"}
    assert missing == {"gpt": 1}
    assert any("1 request(s) failed (boom)" in line for line in lines)


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows) + "\n{torn", encoding="utf-8")


def test_read_user_turns_and_training_files(tmp_path):
    run_dir = tmp_path / "models" / "run-1"
    write_jsonl(run_dir / "train.jsonl", [
        {"messages": [{"role": "user", "content": "q1"}, {"role": "assistant", "content": "a1"}]},
        {"messages": [{"role": "user", "content": "q2"}, {"role": "assistant", "content": "a2"}]},
    ])
    assert training_files(tmp_path / "models", "run-1") == [run_dir / "train.jsonl"]
    assert read_user_turns(training_files(tmp_path / "models", "run-1")) == ["q1", "q2"]
    assert training_files(tmp_path / "models", "run-2") == []


def test_contamination_flags_near_duplicate_questions_only():
    turns = [
        "How should I lay out a small vegetable bed?",
        "Explain chain lubrication for rainy rides.",
    ]
    assert contaminated_items(EVALSET, turns, 0.8) == {"interest-00"}
    assert contaminated_items(EVALSET, [], 0.8) == set()


def test_user_turns_with_unicode_line_separators_survive(tmp_path):
    path = tmp_path / "train.jsonl"
    turn = "a" + chr(0x2028) + "b"
    row = {"messages": [{"role": "user", "content": turn}, {"role": "assistant", "content": "c"}]}
    path.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
    assert read_user_turns([path]) == [turn]
