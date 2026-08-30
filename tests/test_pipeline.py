from datetime import datetime, timedelta, timezone

from personalised_agents.config import ExtractConfig
from personalised_agents.extract.pipeline import aggregate, format_summary, summarise
from personalised_agents.extract.records import Visit

BASE = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)
CONFIG = ExtractConfig()


def visit(minutes, url="https://example.com/a", title="Example", browser="chrome"):
    return Visit(url=url, title=title, visited_at=BASE + timedelta(minutes=minutes), browser=browser)


def test_one_record_per_url():
    records = aggregate([visit(0), visit(5), visit(0, url="https://example.org/b")], CONFIG)
    assert {r.url for r in records} == {"https://example.com/a", "https://example.org/b"}


def test_repeat_visits_collapse_into_parallel_arrays():
    record = aggregate([visit(0), visit(5)], CONFIG)[0]
    assert record.visit_count == 2
    assert len(record.session_ids) == 2
    assert len(record.dwell_seconds) == 2


def test_same_url_in_different_browsers_stays_separate():
    records = aggregate([visit(0), visit(0, browser="firefox")], CONFIG)
    assert {r.browser for r in records} == {"chrome", "firefox"}


def test_session_ids_reflect_the_gap():
    record = aggregate([visit(0), visit(60)], CONFIG)[0]
    assert record.session_ids[0] != record.session_ids[1]


def test_title_uses_the_most_recent_non_empty():
    record = aggregate([visit(0, title="Old"), visit(5, title=""), visit(10, title="New")], CONFIG)[0]
    assert record.title == "New"


def test_records_sorted_by_first_visit():
    records = aggregate([visit(10, url="https://example.org/b"), visit(0)], CONFIG)
    assert records[0].url == "https://example.com/a"


def test_summary_counts_per_browser():
    records = aggregate([visit(0), visit(5), visit(0, browser="firefox")], CONFIG)
    summaries = {s.browser: s for s in summarise(records)}
    assert summaries["chrome"].visit_count == 2
    assert summaries["chrome"].url_count == 1
    assert summaries["firefox"].visit_count == 1


def test_summary_date_range():
    summary = summarise(aggregate([visit(0), visit(60)], CONFIG))[0]
    assert summary.first_visit == BASE
    assert summary.last_visit == BASE + timedelta(minutes=60)


def test_format_summary_mentions_each_browser():
    text = format_summary(summarise(aggregate([visit(0), visit(0, browser="firefox")], CONFIG)))
    assert "chrome" in text and "firefox" in text


def test_empty_input():
    assert aggregate([], CONFIG) == []
    assert summarise([]) == []
