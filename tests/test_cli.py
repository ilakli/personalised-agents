import json
import os

import pytest

from personalised_agents import __version__
from personalised_agents import cli, config
from personalised_agents.cli import main
from tests.pipeline_fakes import make_config


def test_version_is_set():
    assert __version__


def test_no_args_prints_usage_and_fails(capsys):
    assert main([]) == 2
    assert "usage" in capsys.readouterr().err.lower()


def test_unknown_command_exits_nonzero():
    with pytest.raises(SystemExit) as exc:
        main(["nonsense"])
    assert exc.value.code != 0


def test_extract_subcommand_is_registered():
    from personalised_agents.cli import build_parser

    actions = [a for a in build_parser()._actions if a.dest == "command"]
    assert "extract" in actions[0].choices


def test_main_loads_dot_env_from_the_working_directory(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "load_env_file", config.load_env_file)  # undo the conftest guard
    monkeypatch.setattr(os, "environ", {k: v for k, v in os.environ.items() if k != "ANTHROPIC_API_KEY"})
    monkeypatch.chdir(tmp_path)
    make_config(tmp_path)
    (tmp_path / ".env").write_text("ANTHROPIC_API_KEY=sk-ant-test\n", encoding="utf-8")
    assert main(["status", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["keys"]["anthropic"] is True


def test_taste_subcommand_is_registered():
    from personalised_agents.cli import build_parser

    actions = [a for a in build_parser()._actions if a.dest == "command"]
    assert "taste" in actions[0].choices
