from datetime import datetime, timezone

from personalised_agents.enrich.scoring import domain_stats, score_urls
from personalised_agents.extract.records import HistoryRecord

BASE = datetime(2026, 1, 1, tzinfo=timezone.utc)


def record(url, browser="chrome", visits=1, dwell=60, title="T"):
    return HistoryRecord(
        url=url,
        title=title,
        browser=browser,
        visit_times=tuple(BASE for _ in range(visits)),
        session_ids=tuple(f"{browser}-0001" for _ in range(visits)),
        dwell_seconds=tuple(dwell for _ in range(visits)),
    )


def test_score_is_visits_times_dwell():
    [score] = score_urls([record("https://example.com/a", visits=3, dwell=100)])
    assert score.visit_count == 3
    assert score.total_dwell_seconds == 300
    assert score.score == 900


def test_same_url_across_browsers_is_summed():
    scores = score_urls(
        [
            record("https://example.com/a", browser="chrome", visits=2, dwell=100),
            record("https://example.com/a", browser="firefox", visits=1, dwell=50),
        ]
    )
    assert len(scores) == 1
    assert scores[0].visit_count == 3
    assert scores[0].total_dwell_seconds == 250
    assert scores[0].score == 750


def test_sorted_by_score_descending():
    scores = score_urls(
        [
            record("https://example.com/low", visits=1, dwell=10),
            record("https://example.com/high", visits=5, dwell=100),
        ]
    )
    assert [s.url for s in scores] == [
        "https://example.com/high",
        "https://example.com/low",
    ]


def test_title_prefers_non_empty():
    scores = score_urls(
        [
            record("https://example.com/a", browser="chrome", title=""),
            record("https://example.com/a", browser="firefox", title="Real"),
        ]
    )
    assert scores[0].title == "Real"


def test_domain_is_extracted():
    [score] = score_urls([record("https://docs.example.com/a")])
    assert score.domain == "docs.example.com"


def test_domain_stats_counts_urls_and_visits():
    stats = domain_stats(
        [
            record("https://docs.example.com/a", visits=2),
            record("https://docs.example.com/b", visits=1),
            record("https://example.org/c", visits=5),
        ]
    )
    by_domain = {s.domain: s for s in stats}
    assert by_domain["docs.example.com"].visit_count == 3
    assert by_domain["docs.example.com"].url_count == 2
    assert stats[0].domain == "example.org"  # most visits first
