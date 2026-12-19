from dataclasses import replace
from pathlib import Path

from personalised_agents.config import EvaluateConfig, load_config

REPO = Path(__file__).resolve().parents[1]


def test_evaluate_defaults(tmp_path):
    e = load_config(tmp_path / "nope.yaml").evaluate
    assert e.eval_dir == "data/eval"
    assert (e.seed, e.min_per_family, e.judge_mode) == (7, 10, "human")
    assert e.family_counts == {"advice": 40, "decision": 40, "honesty": 20, "restraint": 20}
    assert (e.unseen_max_similarity, e.contamination_threshold) == (0.35, 0.8)
    assert (e.generator_model, e.judge_model) == ("claude-sonnet-5", "claude-sonnet-5")
    assert (e.gpt_model, e.gpt_max_output_tokens, e.gpt_workers) == ("gpt-6.1-sol", 25000, 8)
    assert e.hf_repo == "Qwen/Qwen3.8-27B"
    assert e.hf_revision == "37561816e66b5b9153b1b64c10968c18c1e6f4a0"
    assert (e.modal_gpu, e.chunk_size, e.max_tokens) == ("A100-80GB", 50, 4096)
    assert (e.temperature, e.top_p, e.top_k, e.min_p, e.presence_penalty) == (0.7, 0.8, 20, 0.0, 1.5)
    assert (e.claude_price_in_per_m, e.claude_price_out_per_m) == (2.0, 10.0)
    assert (e.gpt_price_in_per_m, e.gpt_price_out_per_m) == (2.0, 10.0)
    assert e.modal_gpu_per_hour == 2.50


def test_evaluate_overrides_and_ignores_unknown_keys(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("evaluate:\n  min_per_family: 5\n  modal_gpu: A10\n  temperature: 0.5\n  nonsense: 1\n")
    e = load_config(path).evaluate
    assert (e.min_per_family, e.modal_gpu, e.temperature) == (5, "A10", 0.5)
    assert e.chunk_size == 50


def test_shipped_config_matches_the_defaults():
    assert load_config(REPO / "config.yaml").evaluate == EvaluateConfig()


def test_evaluate_config_is_frozen_and_replaceable():
    e = EvaluateConfig()
    assert replace(e, chunk_size=2).chunk_size == 2


def test_style_check_defaults(tmp_path):
    e = load_config(tmp_path / "missing.yaml").evaluate
    assert (e.style_model, e.style_price_in_per_m, e.style_price_out_per_m) == ("claude-haiku-5-5", 0.10, 0.50)
