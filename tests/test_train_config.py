from dataclasses import replace
from pathlib import Path

from personalised_agents.config import TrainConfig, load_config

REPO = Path(__file__).resolve().parents[1]


def test_train_defaults(tmp_path):
    t = load_config(tmp_path / "nope.yaml").train
    assert t.base_model == "Qwen/Qwen3.8-27B"
    assert (t.epochs, t.lora_r, t.lora_alpha, t.n_evals) == (3, 16, 32, 5)
    assert t.learning_rate == 0.0001
    assert t.validation_fraction == 0.05
    assert t.poll_seconds == 30
    assert (t.price_per_million_tokens, t.min_charge_usd) == (1.00, 4.00)
    assert t.models_path == "data/models.json"
    assert t.models_dir == "data/models"


def test_train_overrides(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("train:\n  epochs: 2\n  base_model: other/model\n")
    t = load_config(path).train
    assert (t.epochs, t.base_model) == (2, "other/model")
    assert t.lora_r == 16


def test_shipped_config_matches_the_defaults():
    shipped = load_config(REPO / "config.yaml").train
    assert isinstance(shipped.learning_rate, float)
    assert shipped == TrainConfig()


def test_train_config_is_frozen_and_replaceable():
    assert replace(TrainConfig(), epochs=1).epochs == 1
