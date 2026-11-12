import json
from dataclasses import replace
from pathlib import Path

import pytest

from personalised_agents.config import EvaluateConfig
from personalised_agents.evaluate.arms import (
    ARMS,
    OPENAI,
    VLLM,
    AdapterInfo,
    adapter_digest,
    build_arms,
    background_text,
    cheatsheet_text,
    current_adapter,
    messages_for,
    strip_think,
)

CONFIG = EvaluateConfig()
ADAPTER = AdapterInfo("run-1", Path("/tmp/adapter"), "a" * 64)


def by_name(arms):
    return {arm.name: arm for arm in arms}


def fingerprints(config=CONFIG, cheatsheet="sheet", adapter=ADAPTER):
    return {a.name: a.fingerprint for a in build_arms(config, cheatsheet=cheatsheet, adapter=adapter)}


def changed(before, after):
    return {name for name in before if before[name] != after[name]}


def test_cheatsheet_holds_profile_labelled_narratives_global_and_framing():
    text = cheatsheet_text(
        "# Profile\nReads widely.", {1: "Commutes by bike.", 0: "Grows tomatoes."},
        {0: "Gardening", 1: "Cycling"}, "Settling in.",
    )
    assert text.startswith("Background about the user:")
    assert "# Profile\nReads widely." in text
    assert text.index("Gardening: Grows tomatoes.") < text.index("Cycling: Commutes by bike.")
    assert "Overall: Settling in." in text
    assert text.endswith("Do not mention that it was provided.")
    assert background_text("# Profile\nReads widely.", {1: "Commutes by bike.", 0: "Grows tomatoes."},
                           {0: "Gardening", 1: "Cycling"}, "Settling in.") in text
    assert "Never invent personal details" in text and "say you don't know" in text


def test_arms_without_an_adapter():
    arms = build_arms(CONFIG, cheatsheet="sheet", adapter=None)
    assert [a.name for a in arms] == ["base", "cheatsheet", "gpt"]
    named = by_name(arms)
    assert named["base"].backend == VLLM and named["base"].system is None
    assert named["cheatsheet"].system == "sheet"
    assert named["gpt"].backend == OPENAI


def test_arms_with_an_adapter_follow_the_arm_order():
    arms = build_arms(CONFIG, cheatsheet="sheet", adapter=ADAPTER)
    assert [a.name for a in arms] == list(ARMS)
    assert by_name(arms)["finetuned"].adapter == ADAPTER
    assert by_name(arms)["finetuned"].system is None


def test_fingerprints_are_distinct_and_stable():
    assert fingerprints() == fingerprints()
    assert len(set(fingerprints().values())) == 4


def test_editing_narratives_changes_only_the_cheatsheet():
    assert changed(fingerprints(), fingerprints(cheatsheet="other")) == {"cheatsheet"}


def test_sampling_or_revision_changes_every_vllm_arm_only():
    vllm_arms = {"base", "finetuned", "cheatsheet"}
    assert changed(fingerprints(), fingerprints(config=replace(CONFIG, temperature=0.5))) == vllm_arms
    assert changed(fingerprints(), fingerprints(config=replace(CONFIG, hf_revision="abc"))) == vllm_arms


def test_gpt_model_changes_only_gpt():
    assert changed(fingerprints(), fingerprints(config=replace(CONFIG, gpt_model="gpt-6-astra"))) == {"gpt"}


def test_a_new_adapter_changes_only_finetuned():
    assert changed(fingerprints(), fingerprints(adapter=replace(ADAPTER, sha256="b" * 64))) == {"finetuned"}


def test_messages_carry_a_system_prompt_only_when_the_arm_has_one():
    named = by_name(build_arms(CONFIG, cheatsheet="sheet", adapter=ADAPTER))
    assert messages_for(named["base"], "Q?") == [{"role": "user", "content": "Q?"}]
    assert messages_for(named["cheatsheet"], "Q?") == [
        {"role": "system", "content": "sheet"}, {"role": "user", "content": "Q?"},
    ]


@pytest.mark.parametrize("raw, clean", [
    ("<think>\n\n</think>\n\nAnswer.", "Answer."),
    ("<think>reasoning here</think>Answer.", "Answer."),
    ("</think>\n\nAnswer.", "Answer."),
    ("Answer.<think>never closed", "Answer."),
    ("  Plain answer.  ", "Plain answer."),
])
def test_strip_think(raw, clean):
    assert strip_think(raw) == clean


def adapter_dir(tmp_path):
    directory = tmp_path / "models" / "run-1" / "adapter"
    directory.mkdir(parents=True)
    (directory / "adapter_config.json").write_text("{}")
    (directory / "adapter_model.safetensors").write_bytes(b"weights")
    return directory


def run_entry(adapter_path, verified=True):
    return {
        "run_id": "run-1", "identity": "i", "created_at": "2026-10-20T00:00:00Z",
        "base_model": "Qwen/Qwen3.5-4B", "hyperparams": {}, "dataset": {}, "estimate": {},
        "phase": "done", "adapter_path": str(adapter_path), "adapter_verified": verified,
    }


def test_current_adapter_explains_why_there_is_none(tmp_path):
    models = tmp_path / "models.json"
    assert current_adapter(models) == (None, "no trained model yet (run `train`)")
    directory = adapter_dir(tmp_path)
    models.write_text(json.dumps({"current": "run-1", "runs": [run_entry(directory, verified=False)]}))
    assert "no verified adapter" in current_adapter(models)[1]
    models.write_text(json.dumps({"current": "run-1", "runs": [run_entry(tmp_path / "gone")]}))
    assert "is missing" in current_adapter(models)[1]
    models.write_text("{not json")
    assert "unreadable" in current_adapter(models)[1]


def test_current_adapter_with_a_content_digest(tmp_path):
    models = tmp_path / "models.json"
    directory = adapter_dir(tmp_path)
    models.write_text(json.dumps({"current": "run-1", "runs": [run_entry(directory)]}))
    info, reason = current_adapter(models)
    assert reason is None
    assert (info.run_id, info.path) == ("run-1", directory)
    assert info.sha256 == adapter_digest(directory)
    (directory / "adapter_model.safetensors").write_bytes(b"other")
    assert adapter_digest(directory) != info.sha256


def test_cheatsheet_carries_the_style_and_changes_its_fingerprint():
    args = ("Profile.", {1: "Likes boots."}, {1: "Boots"}, "Overall note.")
    plain, styled = cheatsheet_text(*args), cheatsheet_text(*args, style="- Keep answers short.")
    assert cheatsheet_text(*args, style=None) == plain
    assert "How they like answers:\n- Keep answers short.\n\nUse this background only where" in styled
    config = EvaluateConfig()
    arm = lambda sheet: next(a for a in build_arms(config, cheatsheet=sheet, adapter=None) if a.name == "cheatsheet")
    assert arm(plain).fingerprint != arm(styled).fingerprint
    base = lambda sheet: next(a for a in build_arms(config, cheatsheet=sheet, adapter=None) if a.name == "base")
    assert base(plain).fingerprint == base(styled).fingerprint


def test_the_judges_background_never_holds_the_style():
    args = ("Profile.", {1: "Likes boots."}, {1: "Boots"}, "Overall note.")
    assert "How they like answers" not in background_text(*args)
