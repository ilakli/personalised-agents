from personalised_agents.enrich.clusters import (
    build_label_requests,
    cluster_pages,
    label_clusters,
    parse_label,
)
from personalised_agents.enrich.fetch import PageRecord


def page(url, title, summary, domain="docs.example.com"):
    return PageRecord(
        url=url, title=title, domain=domain, text="t", status="ok",
        fetched_at="2026-08-31T00:00:00+00:00",
        visit_count=1, total_dwell_seconds=60, score=60, summary=summary,
    )


def corpus():
    rockets = [
        page(f"https://example.com/r{i}", f"Rocket engines part {i}",
             "Rocket propulsion, engines, launch vehicles and orbital mechanics.")
        for i in range(4)
    ]
    baking = [
        page(f"https://example.org/b{i}", f"Sourdough baking {i}",
             "Bread baking, sourdough starters, fermentation and ovens.",
             domain="example.org")
        for i in range(4)
    ]
    return rockets + baking


def test_two_topics_separate_into_two_clusters():
    groups = cluster_pages(corpus(), n_clusters=2)
    assert len(groups) == 2
    domains = [{p.domain for p in group} for group in groups]
    assert {"docs.example.com"} in domains and {"example.org"} in domains


def test_single_page_is_one_cluster_without_sklearn():
    groups = cluster_pages([corpus()[0]], n_clusters=8)
    assert len(groups) == 1


def test_n_clusters_is_capped_by_page_count():
    groups = cluster_pages(corpus()[:3], n_clusters=12)
    assert 1 <= len(groups) <= 3


def test_label_requests_carry_member_titles():
    groups = cluster_pages(corpus(), n_clusters=2)
    requests = build_label_requests(groups, model="claude-opus-5")
    assert len(requests) == 2
    assert requests[0]["custom_id"] == "cluster-0"
    content = requests[0]["params"]["messages"][0]["content"]
    assert "part 0" in content or "baking 0" in content


def test_parse_label_takes_first_line_cleaned():
    assert parse_label('"Rocket Engineering."\nMore text') == "Rocket Engineering"
    assert parse_label("") == "Misc"
    assert len(parse_label("x" * 200)) == 60


class FakeBatchClient:
    def __init__(self, texts):
        self.texts = texts

    def run(self, requests):
        return self.texts


def test_label_clusters_assembles():
    groups = cluster_pages(corpus(), n_clusters=2)
    client = FakeBatchClient({"cluster-0": "Big Topic", "cluster-1": "Other Topic"})
    clusters = label_clusters(groups, client, model="claude-opus-5")
    assert [c.label for c in clusters] == ["Big Topic", "Other Topic"]
    assert clusters[0].size == len(groups[0])
    assert len(clusters[0].page_ids) == clusters[0].size
    assert clusters[0].top_domains


def test_missing_label_result_defaults_to_misc():
    groups = cluster_pages(corpus(), n_clusters=2)
    clusters = label_clusters(groups, FakeBatchClient({}), model="claude-opus-5")
    assert {c.label for c in clusters} == {"Misc"}


def test_clusters_round_trip_through_json(tmp_path):
    from personalised_agents.enrich.clusters import Cluster, load_clusters, write_clusters

    clusters = [
        Cluster(cluster_id=0, label="Guides", page_ids=("aa", "bb"), top_domains=("docs.example.com",), size=2),
        Cluster(cluster_id=1, label="Misc", page_ids=("cc",), top_domains=("example.org",), size=1),
    ]
    path = tmp_path / "clusters.json"
    assert write_clusters(clusters, path) == 2
    assert load_clusters(path) == clusters
    assert load_clusters(tmp_path / "missing.json") == []
