from datetime import datetime, timezone

from personalised_agents.extract.chromium import read_chromium_history
from tests.fixtures.synthetic_db import make_chromium_db


def test_one_visit_per_row(tmp_path):
    path = make_chromium_db(
        tmp_path / "History",
        [("https://example.com/a", "A", [13_350_000_000_000_000, 13_350_000_600_000_000])],
    )
    visits = read_chromium_history(path, browser="chrome")
    assert len(visits) == 2
    assert {v.url for v in visits} == {"https://example.com/a"}


def test_timestamps_are_converted(tmp_path):
    path = make_chromium_db(
        tmp_path / "History", [("https://example.com/a", "A", [13_350_000_000_000_000])]
    )
    visits = read_chromium_history(path, browser="chrome")
    assert visits[0].visited_at == datetime(2024, 1, 17, 21, 20, tzinfo=timezone.utc)


def test_browser_label_is_recorded(tmp_path):
    path = make_chromium_db(
        tmp_path / "History", [("https://example.com/a", "A", [13_350_000_000_000_000])]
    )
    assert read_chromium_history(path, browser="brave")[0].browser == "brave"


def test_visits_are_sorted(tmp_path):
    path = make_chromium_db(
        tmp_path / "History",
        [("https://example.com/a", "A", [13_350_000_600_000_000, 13_350_000_000_000_000])],
    )
    visits = read_chromium_history(path, browser="chrome")
    assert visits[0].visited_at < visits[1].visited_at


def test_empty_urls_are_skipped(tmp_path):
    path = make_chromium_db(
        tmp_path / "History",
        [("", "blank", [13_350_000_000_000_000]), ("https://example.org/b", "B", [13_350_000_000_000_000])],
    )
    visits = read_chromium_history(path, browser="chrome")
    assert [v.url for v in visits] == ["https://example.org/b"]


def test_empty_database_returns_empty_list(tmp_path):
    path = make_chromium_db(tmp_path / "History", [])
    assert read_chromium_history(path, browser="chrome") == []


def test_zero_visit_time_is_excluded(tmp_path):
    path = make_chromium_db(
        tmp_path / "History",
        [("https://example.com/a", "A", [0, 13_350_000_000_000_000])],
    )
    visits = read_chromium_history(path, browser="chrome")
    assert len(visits) == 1
    assert visits[0].visited_at == datetime(2024, 1, 17, 21, 20, tzinfo=timezone.utc)
