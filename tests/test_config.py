import pytest

from personalised_agents.config import (
    MissingSecretError,
    load_config,
    require_env,
)


def test_defaults_when_file_absent(tmp_path):
    config = load_config(tmp_path / "nope.yaml")
    assert config.extract.session_gap_minutes == 30
    assert config.extract.max_dwell_seconds == 1800
    assert config.extract.default_dwell_seconds == 60
    assert config.extract.browsers == ("auto",)
    assert config.extract.output_path == "data/history.jsonl"


def test_file_values_override_defaults(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text(
        "extract:\n"
        "  session_gap_minutes: 15\n"
        "  browsers: [chrome, firefox]\n"
    )
    config = load_config(path)
    assert config.extract.session_gap_minutes == 15
    assert config.extract.browsers == ("chrome", "firefox")
    assert config.extract.max_dwell_seconds == 1800


def test_unknown_keys_are_preserved_but_ignored(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("extract:\n  future_knob: 7\nenrich:\n  top_pages: 1500\n")
    config = load_config(path)
    assert config.raw["enrich"]["top_pages"] == 1500
    assert config.extract.session_gap_minutes == 30


def test_require_env_returns_value(monkeypatch):
    monkeypatch.setenv("EXAMPLE_KEY", "value")
    assert require_env("EXAMPLE_KEY") == "value"


def test_require_env_raises_when_missing(monkeypatch):
    monkeypatch.delenv("EXAMPLE_KEY", raising=False)
    with pytest.raises(MissingSecretError) as exc:
        require_env("EXAMPLE_KEY")
    assert "EXAMPLE_KEY" in str(exc.value)


def test_require_env_raises_when_empty(monkeypatch):
    monkeypatch.setenv("EXAMPLE_KEY", "   ")
    with pytest.raises(MissingSecretError):
        require_env("EXAMPLE_KEY")
