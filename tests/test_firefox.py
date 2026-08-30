from datetime import datetime, timezone

from personalised_agents.extract.firefox import read_firefox_history
from tests.fixtures.synthetic_db import make_firefox_db


def test_one_visit_per_row(tmp_path):
    path = make_firefox_db(
        tmp_path / "places.sqlite",
        [("https://example.org/b", "B", [1_700_000_000_000_000, 1_700_000_600_000_000])],
    )
    assert len(read_firefox_history(path)) == 2


def test_timestamps_are_converted(tmp_path):
    path = make_firefox_db(
        tmp_path / "places.sqlite", [("https://example.org/b", "B", [1_700_000_000_000_000])]
    )
    visits = read_firefox_history(path)
    assert visits[0].visited_at == datetime(2023, 11, 14, 22, 13, 20, tzinfo=timezone.utc)


def test_browser_defaults_to_firefox(tmp_path):
    path = make_firefox_db(
        tmp_path / "places.sqlite", [("https://example.org/b", "B", [1_700_000_000_000_000])]
    )
    assert read_firefox_history(path)[0].browser == "firefox"


def test_null_titles_become_empty_strings(tmp_path):
    path = make_firefox_db(
        tmp_path / "places.sqlite", [("https://example.org/b", None, [1_700_000_000_000_000])]
    )
    assert read_firefox_history(path)[0].title == ""


def test_empty_database_returns_empty_list(tmp_path):
    path = make_firefox_db(tmp_path / "places.sqlite", [])
    assert read_firefox_history(path) == []
