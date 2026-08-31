import json
from datetime import datetime, timedelta, timezone

from personalised_agents.enrich.trails import build_trails, write_trails
from personalised_agents.extract.records import HistoryRecord

BASE = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)


def record(url, visit_specs, title="T"):
    """visit_specs: list of (minutes_offset, session_id)."""
    return HistoryRecord(
        url=url, title=title, browser="chrome",
        visit_times=tuple(BASE + timedelta(minutes=m) for m, _ in visit_specs),
        session_ids=tuple(s for _, s in visit_specs),
        dwell_seconds=tuple(60 for _ in visit_specs),
    )


def test_covisited_pages_form_a_trail():
    records = [
        record("https://example.com/a", [(0, "chrome-0001")]),
        record("https://example.com/b", [(5, "chrome-0001")]),
    ]
    [trail] = build_trails(records)
    assert trail.session_id == "chrome-0001"
    assert [p["url"] for p in trail.pages] == [
        "https://example.com/a",
        "https://example.com/b",
    ]
    assert trail.started_at == BASE.isoformat()


def test_single_url_sessions_are_dropped():
    records = [
        record("https://example.com/a", [(0, "chrome-0001"), (3, "chrome-0001")]),
    ]
    assert build_trails(records) == []


def test_one_url_in_many_sessions_splits_correctly():
    records = [
        record("https://example.com/a", [(0, "chrome-0001"), (120, "chrome-0002")]),
        record("https://example.com/b", [(5, "chrome-0001")]),
        record("https://example.com/c", [(125, "chrome-0002")]),
    ]
    trails = build_trails(records)
    assert [t.session_id for t in trails] == ["chrome-0001", "chrome-0002"]


def test_pages_ordered_by_time_within_a_trail():
    records = [
        record("https://example.com/b", [(9, "chrome-0001")]),
        record("https://example.com/a", [(1, "chrome-0001")]),
    ]
    [trail] = build_trails(records)
    assert [p["url"] for p in trail.pages] == [
        "https://example.com/a",
        "https://example.com/b",
    ]


def test_write_trails_jsonl(tmp_path):
    records = [
        record("https://example.com/a", [(0, "chrome-0001")]),
        record("https://example.com/b", [(5, "chrome-0001")]),
    ]
    path = tmp_path / "corpus" / "trails.jsonl"
    assert write_trails(build_trails(records), path) == 1
    line = json.loads(path.read_text().splitlines()[0])
    assert line["session_id"] == "chrome-0001"
    assert len(line["pages"]) == 2
