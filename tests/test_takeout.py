import json
from datetime import datetime, timezone

import pytest

from personalised_agents.extract.takeout import read_takeout_history


def write_takeout(tmp_path, entries):
    path = tmp_path / "BrowserHistory.json"
    path.write_text(json.dumps({"Browser History": entries}))
    return path


def test_parses_entries(tmp_path):
    path = write_takeout(
        tmp_path,
        [
            {"title": "A", "url": "https://example.com/a", "time_usec": 1_700_000_000_000_000},
            {"title": "B", "url": "https://example.org/b", "time_usec": 1_700_000_600_000_000},
        ],
    )
    visits = read_takeout_history(path)
    assert [v.url for v in visits] == ["https://example.com/a", "https://example.org/b"]


def test_time_usec_is_unix_microseconds(tmp_path):
    path = write_takeout(
        tmp_path,
        [{"title": "A", "url": "https://example.com/a", "time_usec": 1_700_000_000_000_000}],
    )
    assert read_takeout_history(path)[0].visited_at == datetime(
        2023, 11, 14, 22, 13, 20, tzinfo=timezone.utc
    )


def test_browser_label_defaults_to_takeout(tmp_path):
    path = write_takeout(
        tmp_path,
        [{"title": "A", "url": "https://example.com/a", "time_usec": 1_700_000_000_000_000}],
    )
    assert read_takeout_history(path)[0].browser == "takeout"


def test_entries_without_a_url_are_skipped(tmp_path):
    path = write_takeout(
        tmp_path,
        [
            {"title": "A", "time_usec": 1_700_000_000_000_000},
            {"title": "B", "url": "https://example.org/b", "time_usec": 1_700_000_600_000_000},
        ],
    )
    assert [v.url for v in read_takeout_history(path)] == ["https://example.org/b"]


def test_visits_are_sorted(tmp_path):
    path = write_takeout(
        tmp_path,
        [
            {"title": "B", "url": "https://example.org/b", "time_usec": 1_700_000_600_000_000},
            {"title": "A", "url": "https://example.com/a", "time_usec": 1_700_000_000_000_000},
        ],
    )
    assert [v.url for v in read_takeout_history(path)] == [
        "https://example.com/a",
        "https://example.org/b",
    ]


def test_wrong_shape_raises(tmp_path):
    path = tmp_path / "BrowserHistory.json"
    path.write_text(json.dumps({"Something Else": []}))
    with pytest.raises(ValueError):
        read_takeout_history(path)
