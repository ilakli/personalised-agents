import pytest

from personalised_agents.config import (
    MissingSecretError,
    load_config,
    load_env_file,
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


def test_taste_defaults(tmp_path):
    config = load_config(tmp_path / "missing.yaml")
    t = config.taste
    assert (t.dir, t.narrow_per_axis, t.holdout_per_axis) == ("data/taste", 12, 3)
    assert (t.overgenerate, t.short_max_words, t.pair_model, t.seed) == (1.25, 120, "claude-sonnet-5", 7)


def test_taste_section_is_read(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("taste:\n  narrow_per_axis: 4\n  dir: elsewhere\n", encoding="utf-8")
    assert load_config(path).taste.narrow_per_axis == 4
    assert load_config(path).taste.dir == "elsewhere"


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


def test_load_env_file_fills_only_names_the_shell_left_unset(tmp_path):
    path = tmp_path / ".env"
    path.write_text(
        "# keys\n"
        "\n"
        "ANTHROPIC_API_KEY=sk-ant-from-file\n"
        'export TOGETHER_API_KEY="tg-quoted"\n'
        "OPENAI_API_KEY='sk-single'\n"
        "FROM_SHELL=from-file\n"
        "BLANK_IN_SHELL=from-file\n"
        "not a line\n",
        encoding="utf-8",
    )
    environ = {"FROM_SHELL": "from-shell", "BLANK_IN_SHELL": ""}
    load_env_file(path, environ)
    assert environ == {
        "FROM_SHELL": "from-shell", "BLANK_IN_SHELL": "from-file",
        "ANTHROPIC_API_KEY": "sk-ant-from-file", "TOGETHER_API_KEY": "tg-quoted",
        "OPENAI_API_KEY": "sk-single",
    }


def test_load_env_file_without_a_file_does_nothing(tmp_path):
    environ = {}
    load_env_file(tmp_path / ".env", environ)
    assert environ == {}


def test_a_missing_secret_mentions_dot_env(monkeypatch):
    monkeypatch.delenv("EXAMPLE_KEY", raising=False)
    with pytest.raises(MissingSecretError, match=r"\.env"):
        require_env("EXAMPLE_KEY")
