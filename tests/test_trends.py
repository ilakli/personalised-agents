from datetime import datetime, timedelta, timezone

from personalised_agents.enrich.trends import compute_trends
from personalised_agents.extract.records import HistoryRecord

NOW = datetime(2026, 8, 31, tzinfo=timezone.utc)


def record(url, days_ago_list):
    times = tuple(NOW - timedelta(days=d) for d in days_ago_list)
    return HistoryRecord(
        url=url, title="T", browser="chrome",
        visit_times=times,
        session_ids=tuple("chrome-0001" for _ in times),
        dwell_seconds=tuple(60 for _ in times),
    )


def test_new_interest_is_rising():
    records = [record("https://newthing.example.com/a", [1, 2, 3, 5, 8])]
    [trend] = compute_trends(records, now=NOW)
    assert trend.direction == "rising"
    assert trend.recent_visits == 5


def test_abandoned_interest_is_fading():
    records = [record("https://oldthing.example.org/a", [200, 210, 220, 230, 240])]
    [trend] = compute_trends(records, now=NOW)
    assert trend.direction == "fading"
    assert trend.older_visits == 5


def test_steady_interest_is_omitted():
    days = [1, 15, 30, 45, 75, 105, 135, 165]
    records = [record("https://steady.example.com/a", days)]
    assert compute_trends(records, now=NOW) == []


def test_min_visits_gate():
    records = [record("https://tiny.example.com/a", [1, 2])]
    assert compute_trends(records, now=NOW) == []


def test_rising_sorted_before_fading():
    records = [
        record("https://oldthing.example.org/a", [200, 210, 220, 230, 240]),
        record("https://newthing.example.com/a", [1, 2, 3, 5, 8]),
    ]
    trends = compute_trends(records, now=NOW)
    assert [t.direction for t in trends] == ["rising", "fading"]
