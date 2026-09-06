from datetime import datetime, timedelta, timezone

import pytest

from personalised_agents.curate.store import Decision
from personalised_agents.enrich.clusters import Cluster
from personalised_agents.enrich.fetch import PageRecord
from personalised_agents.enrich.intent import (
    IntentRecord,
    cluster_bundle,
    effective_narratives,
    global_bundle,
    intent_id,
    read_intent,
    strip_tags,
    undecided_intent,
    write_intent,
)
from personalised_agents.extract.records import HistoryRecord

NOW = datetime(2026, 9, 1, tzinfo=timezone.utc)


def page(i, score=100):
    return PageRecord(
        url=f"https://docs.example.com/{i}", title=f"Guide {i}", domain="docs.example.com",
        text="body", status="ok", fetched_at="t", visit_count=1, total_dwell_seconds=60,
        score=score - i, summary=f"About guide {i}.",
    )


def record(url, days_ago, dwell=(30, 90)):
    when = NOW - timedelta(days=days_ago)
    return HistoryRecord(
        url=url, title="T", browser="chrome",
        visit_times=tuple(when + timedelta(minutes=m) for m in range(len(dwell))),
        session_ids=tuple(f"s{days_ago}" for _ in dwell),
        dwell_seconds=tuple(dwell),
    )


@pytest.fixture
def world():
    pages = [page(i) for i in range(20)]
    pages_by_id = {p.page_id: p for p in pages}
    cluster = Cluster(
        cluster_id=2, label="Guides", page_ids=tuple(p.page_id for p in pages),
        top_domains=("docs.example.com",), size=len(pages),
    )
    records_by_url = {
        pages[0].url: [record(pages[0].url, days_ago=5)],
        pages[1].url: [record(pages[1].url, days_ago=100, dwell=(10, 20, 300))],
        pages[2].url: [record(pages[2].url, days_ago=2)],
    }
    trails = [
        {"pages": [{"url": pages[0].url, "title": "Guide 0"}, {"url": "https://example.org/x", "title": "Other"}]},
        {"pages": [{"url": "https://example.org/y", "title": "Elsewhere"}, {"url": "https://example.org/z", "title": "Nope"}]},
    ]
    return pages, pages_by_id, cluster, records_by_url, trails


def make_bundle(world, **overrides):
    pages, pages_by_id, cluster, records_by_url, trails = world
    kwargs = dict(now=NOW, total_visits=100, recent_days=60, min_visits=2)
    kwargs.update(overrides)
    return cluster_bundle(cluster, pages_by_id, trails, records_by_url, **kwargs)


def test_bundle_caps_pages_and_trails_and_uses_only_cluster_trails(world):
    bundle = make_bundle(world)
    assert bundle["kind"] == "cluster" and bundle["cluster_id"] == 2 and bundle["label"] == "Guides"
    assert len(bundle["pages"]) == 15
    assert bundle["pages"][0] == {"title": "Guide 0", "summary": "About guide 0."}
    assert bundle["trails"] == [["Guide 0", "Other"]]


def test_bundle_statistics_are_integers_and_dates(world):
    bundle = make_bundle(world)
    assert bundle["visit_count"] == 7
    assert bundle["visit_share_permille"] == 70
    assert bundle["dwell_total_seconds"] == 30 + 90 + 10 + 20 + 300 + 30 + 90
    assert bundle["dwell_median_seconds"] == 30
    assert bundle["dwell_max_seconds"] == 300
    assert bundle["first_seen"] == "2026-05-24"
    assert bundle["last_seen"] == "2026-08-30"
    assert bundle["trend"] in ("rising", "steady", "fading")
    for value in bundle.values():
        assert not isinstance(value, float)


def test_trend_direction_follows_recent_versus_older_rate(world):
    # 4 recent visits over 60d (rate 0.067) vs 3 older over the 40d before the
    # window (rate 0.075): neither side doubles the other -> steady.
    assert make_bundle(world)["trend"] == "steady"
    # 400 days later every visit is "older": fading.
    assert make_bundle(world, now=NOW + timedelta(days=400))["trend"] == "fading"
    # Only recent visits: rising.
    pages, pages_by_id, cluster, records_by_url, trails = world
    recent_only = {k: v for k, v in records_by_url.items() if k != pages[1].url}
    assert cluster_bundle(cluster, pages_by_id, trails, recent_only, now=NOW, total_visits=100, recent_days=60, min_visits=2)["trend"] == "rising"


def test_bundle_without_history_records_degrades_to_zeroes(world):
    pages, pages_by_id, cluster, _, trails = world
    bundle = cluster_bundle(cluster, pages_by_id, trails, {}, now=NOW, total_visits=0, recent_days=60, min_visits=2)
    assert bundle["visit_count"] == 0 and bundle["visit_share_permille"] == 0
    assert bundle["first_seen"] == "" and bundle["last_seen"] == "" and bundle["trend"] == "steady"


def test_intent_id_is_content_addressed_and_stable(world):
    a = intent_id(make_bundle(world))
    b = intent_id(make_bundle(world))
    assert a == b and len(a) == 64
    assert intent_id(global_bundle(["x [t]"])) != a
    assert global_bundle(["one", "two"]) == {"kind": "global", "narratives": ["one", "two"]}


def test_strip_tags_removes_bracketed_evidence():
    assert strip_tags("You read a lot [repeat visits: 23]. Then more [trail: a > b].") == "You read a lot. Then more."


def rec(intent, cluster_id=1, narrative="N [t].", kind="cluster"):
    return IntentRecord(
        intent_id=intent, kind=kind, cluster_id=cluster_id, label="L", active=True,
        since="2026-06", stage="exploring", narrative=narrative, evidence_tags=("t",),
    )


def test_intent_round_trip(tmp_path):
    records = [rec("a" * 64), rec("b" * 64, cluster_id=None, kind="global")]
    path = tmp_path / "intent.jsonl"
    assert write_intent(records, path) == 2
    assert read_intent(path) == records
    assert read_intent(tmp_path / "missing.jsonl") == []


def decision(item, verdict, payload=None):
    return Decision(item_id=item, mode="intent", verdict=verdict, ts="2026-09-01T00:00:00+00:00", payload=payload)


def test_effective_narratives_keep_edit_reject_and_ignore_other_modes():
    records = [rec("a" * 64, 1, "kept [t]."), rec("b" * 64, 2, "orig [t]."), rec("c" * 64, 3), rec("d" * 64, None, "global [t].", kind="global")]
    decisions = {
        "a" * 64: decision("a" * 64, "keep"),
        "b" * 64: decision("b" * 64, "edit", {"narrative": "edited."}),
        "c" * 64: decision("c" * 64, "reject"),
        "d" * 64: Decision(item_id="d" * 64, mode="examples", verdict="keep", ts="t"),
    }
    assert effective_narratives(records, decisions) == {1: "kept [t].", 2: "edited."}
    assert [r.intent_id for r in undecided_intent(records, decisions)] == ["d" * 64]
