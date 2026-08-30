import pytest

from personalised_agents import __version__
from personalised_agents.cli import main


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
