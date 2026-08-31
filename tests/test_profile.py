from datetime import datetime, timezone

from personalised_agents.enrich.clusters import Cluster
from personalised_agents.enrich.profile import CorpusStats, render_profile, write_profile
from personalised_agents.enrich.trends import Trend

NOW = datetime(2026, 8, 31, tzinfo=timezone.utc)

STATS = CorpusStats(
    page_count=10, domain_count=3,
    first_visit="2025-01-01", last_visit="2026-08-30",
)

CLUSTERS = [
    Cluster(0, "Rocket Engineering", ("p1", "p2"), ("docs.example.com",), 2),
    Cluster(1, "Sourdough Baking", ("p3",), ("example.org",), 1),
]

TRENDS = [
    Trend("new.example.com", 10, 1, 0.2, 0.01, "rising"),
    Trend("old.example.org", 1, 20, 0.01, 0.2, "fading"),
]


def test_profile_lists_interests_by_size():
    text = render_profile(CLUSTERS, TRENDS, STATS, NOW)
    assert "## Interests" in text
    assert text.index("Rocket Engineering") < text.index("Sourdough Baking")
    assert "docs.example.com" in text


def test_profile_shows_trends_sections():
    text = render_profile(CLUSTERS, TRENDS, STATS, NOW)
    assert "## Rising" in text and "new.example.com" in text
    assert "## Fading" in text and "old.example.org" in text


def test_empty_trends_sections_are_omitted():
    text = render_profile(CLUSTERS, [], STATS, NOW)
    assert "## Rising" not in text and "## Fading" not in text


def test_stats_are_present():
    text = render_profile(CLUSTERS, [], STATS, NOW)
    assert "10 pages" in text and "3 domains" in text


def test_write_profile_creates_parents(tmp_path):
    path = tmp_path / "corpus" / "profile.md"
    write_profile("# hi\n", path)
    assert path.read_text() == "# hi\n"
