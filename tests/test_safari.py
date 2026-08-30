from datetime import datetime, timezone

from personalised_agents.extract.safari import read_safari_history
from tests.fixtures.synthetic_db import make_safari_db


def test_one_visit_per_row(tmp_path):
    path = make_safari_db(
        tmp_path / "History.db",
        [("https://test.invalid/c", "C", [700_000_000.0, 700_000_600.0])],
    )
    assert len(read_safari_history(path)) == 2


def test_timestamps_are_converted(tmp_path):
    path = make_safari_db(
        tmp_path / "History.db", [("https://test.invalid/c", "C", [700_000_000.0])]
    )
    visits = read_safari_history(path)
    assert visits[0].visited_at == datetime(2023, 3, 8, 20, 26, 40, tzinfo=timezone.utc)


def test_title_comes_from_the_visit_row(tmp_path):
    path = make_safari_db(
        tmp_path / "History.db", [("https://test.invalid/c", "C", [700_000_000.0])]
    )
    assert read_safari_history(path)[0].title == "C"


def test_browser_defaults_to_safari(tmp_path):
    path = make_safari_db(
        tmp_path / "History.db", [("https://test.invalid/c", "C", [700_000_000.0])]
    )
    assert read_safari_history(path)[0].browser == "safari"


def test_empty_database_returns_empty_list(tmp_path):
    path = make_safari_db(tmp_path / "History.db", [])
    assert read_safari_history(path) == []
