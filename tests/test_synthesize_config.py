from personalised_agents.config import load_config


def test_synthesize_defaults(tmp_path):
    s = load_config(tmp_path / "nope.yaml").synthesize
    assert s.total_examples == 3000
    assert (s.mix_interest, s.mix_recall, s.mix_curation, s.mix_absorption, s.mix_self) == (
        0.30, 0.25, 0.20, 0.15, 0.10,
    )
    assert s.generic_fraction == 0.10
    assert s.holdout_fraction == 0.10
    assert s.synthesis_model == "claude-sonnet-5"
    assert s.candidates_path == "data/sft_candidates.jsonl"
    assert s.dataset_path == "data/sft_dataset.jsonl"


def test_synthesize_overrides(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("synthesize:\n  total_examples: 100\n  seed: 1\n")
    s = load_config(path).synthesize
    assert s.total_examples == 100
    assert s.seed == 1
    assert s.mix_interest == 0.30
