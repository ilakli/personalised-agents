from datetime import datetime, timezone

from personalised_agents.extract.records import (
    HistoryRecord,
    Visit,
    read_jsonl,
    write_jsonl,
)


def _record() -> HistoryRecord:
    return HistoryRecord(
        url="https://example.com/a",
        title="Example A",
        browser="chrome",
        visit_times=(
            datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc),
            datetime(2026, 1, 2, 12, 0, tzinfo=timezone.utc),
        ),
        session_ids=("chrome-0001", "chrome-0002"),
        dwell_seconds=(90, 30),
    )


def test_visit_holds_a_single_visit():
    visit = Visit(
        url="https://example.org/b",
        title="Example B",
        visited_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        browser="firefox",
    )
    assert visit.url == "https://example.org/b"


def test_derived_counts():
    record = _record()
    assert record.visit_count == 2
    assert record.total_dwell_seconds == 120


def test_parallel_arrays_must_be_the_same_length():
    import pytest

    with pytest.raises(ValueError):
        HistoryRecord(
            url="https://example.com/a",
            title="Example A",
            browser="chrome",
            visit_times=(datetime(2026, 1, 1, tzinfo=timezone.utc),),
            session_ids=("chrome-0001", "chrome-0002"),
            dwell_seconds=(90,),
        )


def test_roundtrip_through_jsonl(tmp_path):
    path = tmp_path / "nested" / "history.jsonl"
    assert write_jsonl([_record()], path) == 1
    assert read_jsonl(path) == [_record()]


def test_jsonl_is_one_object_per_line(tmp_path):
    path = tmp_path / "history.jsonl"
    write_jsonl([_record(), _record()], path)
    lines = path.read_text().strip().splitlines()
    assert len(lines) == 2
    assert lines[0].startswith("{") and lines[0].endswith("}")
