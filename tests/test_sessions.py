from datetime import datetime, timedelta, timezone

from personalised_agents.extract.records import Visit
from personalised_agents.extract.sessions import assign_sessions

BASE = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)


def visit(minutes: float, url: str = "https://example.com/a", browser: str = "chrome") -> Visit:
    return Visit(
        url=url,
        title="Example",
        visited_at=BASE + timedelta(minutes=minutes),
        browser=browser,
    )


def test_visits_within_the_gap_share_a_session():
    result = assign_sessions([visit(0), visit(10), visit(25)])
    assert {r.session_id for r in result} == {"chrome-0001"}


def test_a_gap_larger_than_the_threshold_starts_a_new_session():
    result = assign_sessions([visit(0), visit(31)])
    assert [r.session_id for r in result] == ["chrome-0001", "chrome-0002"]


def test_gap_boundary_is_inclusive_of_the_same_session():
    result = assign_sessions([visit(0), visit(30)], gap_minutes=30)
    assert [r.session_id for r in result] == ["chrome-0001", "chrome-0001"]


def test_visits_are_sorted_before_grouping():
    result = assign_sessions([visit(31), visit(0)])
    assert [r.visit.visited_at for r in result] == [BASE, BASE + timedelta(minutes=31)]
    assert [r.session_id for r in result] == ["chrome-0001", "chrome-0002"]


def test_browsers_are_sessionised_independently():
    result = assign_sessions([visit(0), visit(1, browser="firefox")])
    by_browser = {r.visit.browser: r.session_id for r in result}
    assert by_browser == {"chrome": "chrome-0001", "firefox": "firefox-0001"}


def test_dwell_is_the_gap_to_the_next_visit_in_the_session():
    result = assign_sessions([visit(0), visit(5)])
    assert result[0].dwell_seconds == 300


def test_dwell_is_capped():
    result = assign_sessions([visit(0), visit(20)], max_dwell_seconds=600)
    assert result[0].dwell_seconds == 600


def test_last_visit_in_a_session_gets_the_default_dwell():
    result = assign_sessions([visit(0), visit(5)], default_dwell_seconds=45)
    assert result[-1].dwell_seconds == 45


def test_empty_input_returns_empty_list():
    assert assign_sessions([]) == []
