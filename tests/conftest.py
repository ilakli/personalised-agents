import pytest


@pytest.fixture(autouse=True)
def no_dot_env(monkeypatch):
    """pytest runs from the repo root: never load the real .env (and its real
    keys) into a test. The one test of loading re-enables it in a temp dir."""
    monkeypatch.setattr("personalised_agents.cli.load_env_file", lambda path: None)
