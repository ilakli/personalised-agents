import json

from personalised_agents.curate.store import Decision, append_decision
from personalised_agents.enrich.fetch import PageRecord, write_page
from personalised_agents.enrich.trails import Trail, write_trails
from personalised_agents.synthesize.inputs import (
    is_holdout,
    load_bundle,
    page_item_id,
    read_trails,
    vetoed_page_ids,
    write_holdout,
)


def page(url, score=100):
    return PageRecord(
        url=url, title="T", domain="docs.example.com", text="body", status="ok",
        fetched_at="2026-09-01T00:00:00+00:00", visit_count=1,
        total_dwell_seconds=60, score=score, summary="S",
    )


def make_corpus(tmp_path, urls):
    corpus = tmp_path / "corpus"
    for url in urls:
        write_page(page(url), corpus / "pages")
    (corpus / "profile.md").write_text("# Browsing profile\n", encoding="utf-8")
    # Create trail with at least 2 pages (requirement for trail to survive scrubbing)
    trail_pages = [{"url": url, "title": "T", "visited_at": f"t{i}"} for i, url in enumerate(urls[:2])]
    if len(trail_pages) < 2 and len(urls) >= 2:
        # If we somehow have fewer than 2 pages, pad with more
        trail_pages = [{"url": url, "title": "T", "visited_at": f"t{i}"} for i, url in enumerate(urls[:2])]
    write_trails(
        [Trail("chrome-0001", "chrome", "a", "b", tuple(trail_pages))],
        corpus / "trails.jsonl",
    )
    return corpus


def test_holdout_is_deterministic_and_roughly_fractional():
    ids = [f"{i:016x}" for i in range(1000)]
    held = [i for i in ids if is_holdout(i, 0.1)]
    assert held == [i for i in ids if is_holdout(i, 0.1)]  # stable
    assert 50 <= len(held) <= 150  # ~10%
    assert not any(is_holdout(i, 0) for i in ids)


def test_bundle_excludes_holdout_pages(tmp_path):
    corpus = make_corpus(tmp_path, [f"https://docs.example.com/{i}" for i in range(50)])
    bundle = load_bundle(corpus, tmp_path / "decisions.jsonl", holdout_fraction=0.1)
    train_ids = {p.page_id for p in bundle.pages}
    assert set(bundle.holdout_ids).isdisjoint(train_ids)
    assert len(train_ids) + len(bundle.holdout_ids) == 50


def test_page_vetoes_excluded_from_pages_and_trails(tmp_path):
    urls = [f"https://docs.example.com/{i}" for i in range(5)]
    corpus = tmp_path / "corpus"
    for url in urls:
        write_page(page(url), corpus / "pages")
    (corpus / "profile.md").write_text("# Browsing profile\n", encoding="utf-8")
    # Trail with vetoed page and two clean pages
    write_trails(
        [Trail("chrome-0001", "chrome", "a", "b", (
            {"url": urls[0], "title": "T", "visited_at": "a"},
            {"url": urls[1], "title": "T", "visited_at": "b"},
            {"url": urls[2], "title": "T", "visited_at": "c"},
        ))],
        corpus / "trails.jsonl",
    )
    decisions = tmp_path / "decisions.jsonl"
    append_decision(decisions, Decision(
        item_id=page_item_id(urls[0]), mode="pages", verdict="veto",
        ts="2026-09-01T00:00:00+00:00",
    ))
    bundle = load_bundle(corpus, decisions, holdout_fraction=0)
    assert urls[0] not in {p.url for p in bundle.pages}
    assert len(bundle.pages) == 4
    # Trail should still exist but with vetoed page removed
    assert len(bundle.trails) == 1
    assert len(bundle.trails[0]["pages"]) == 2
    assert urls[0] not in {e["url"] for e in bundle.trails[0]["pages"]}


def test_bundle_carries_profile_and_trails(tmp_path):
    corpus = make_corpus(tmp_path, ["https://docs.example.com/a", "https://docs.example.com/b"])
    bundle = load_bundle(corpus, tmp_path / "none.jsonl", holdout_fraction=0)
    assert bundle.profile.startswith("# Browsing profile")
    assert len(bundle.trails) == 1


def test_trail_dropped_when_scrubbed_below_two_pages(tmp_path):
    """Trail with only one non-vetoed page gets dropped."""
    urls = [f"https://docs.example.com/{i}" for i in range(3)]
    corpus = tmp_path / "corpus"
    for url in urls:
        write_page(page(url), corpus / "pages")
    (corpus / "profile.md").write_text("# Browsing profile\n", encoding="utf-8")
    # Trail with two vetoed pages and one clean page
    write_trails(
        [Trail("chrome-0001", "chrome", "a", "b", (
            {"url": urls[0], "title": "T", "visited_at": "a"},
            {"url": urls[1], "title": "T", "visited_at": "b"},
            {"url": urls[2], "title": "T", "visited_at": "c"},
        ))],
        corpus / "trails.jsonl",
    )
    decisions = tmp_path / "decisions.jsonl"
    append_decision(decisions, Decision(
        item_id=page_item_id(urls[0]), mode="pages", verdict="veto",
        ts="2026-09-01T00:00:00+00:00",
    ))
    append_decision(decisions, Decision(
        item_id=page_item_id(urls[1]), mode="pages", verdict="veto",
        ts="2026-09-01T00:00:00+00:00",
    ))
    bundle = load_bundle(corpus, decisions, holdout_fraction=0)
    # Trail should be dropped since it has fewer than 2 pages after scrubbing
    assert len(bundle.trails) == 0


def test_trail_excludes_holdout_pages(tmp_path):
    """Holdout pages are removed from trails."""
    # Create 10 pages so we can reliably identify a holdout at fraction=0.5
    urls = [f"https://docs.example.com/{i}" for i in range(10)]
    corpus = tmp_path / "corpus"
    for url in urls:
        write_page(page(url), corpus / "pages")
    (corpus / "profile.md").write_text("# Browsing profile\n", encoding="utf-8")

    # Find which url will be in holdout at 0.5 fraction
    from personalised_agents.synthesize.inputs import is_holdout, _page_id_from_url
    holdout_url = None
    for url in urls:
        page_id = _page_id_from_url(url)
        if is_holdout(page_id, 0.5):
            holdout_url = url
            break
    assert holdout_url is not None, "Should find a holdout page at 0.5 fraction"

    # Create trail with the holdout page and clean pages
    clean_urls = [u for u in urls if u != holdout_url]
    write_trails(
        [Trail("chrome-0001", "chrome", "a", "b", (
            {"url": holdout_url, "title": "T", "visited_at": "a"},
            {"url": clean_urls[0], "title": "T", "visited_at": "b"},
            {"url": clean_urls[1], "title": "T", "visited_at": "c"},
        ))],
        corpus / "trails.jsonl",
    )

    bundle = load_bundle(corpus, tmp_path / "decisions.jsonl", holdout_fraction=0.5)
    # Trail should still exist but holdout page removed
    assert len(bundle.trails) == 1
    assert len(bundle.trails[0]["pages"]) == 2
    assert holdout_url not in {e["url"] for e in bundle.trails[0]["pages"]}


def test_vetoed_page_ids_returns_only_vetoed_pages(tmp_path):
    urls = [f"https://docs.example.com/{i}" for i in range(3)]
    corpus = tmp_path / "corpus"
    for url in urls:
        write_page(page(url), corpus / "pages")
    decisions = tmp_path / "decisions.jsonl"
    vetoed = page(urls[0])
    append_decision(decisions, Decision(
        item_id=page_item_id(urls[0]), mode="pages", verdict="veto",
        ts="2026-09-01T00:00:00+00:00",
    ))
    result = vetoed_page_ids(corpus, decisions)
    assert result == {vetoed.page_id}


def test_vetoed_page_ids_empty_when_no_vetoes(tmp_path):
    urls = [f"https://docs.example.com/{i}" for i in range(2)]
    corpus = tmp_path / "corpus"
    for url in urls:
        write_page(page(url), corpus / "pages")
    result = vetoed_page_ids(corpus, tmp_path / "absent.jsonl")
    assert result == set()


def test_write_holdout_and_read_trails(tmp_path):
    write_holdout(("aa", "bb"), tmp_path / "nested" / "holdout.json")
    assert json.loads((tmp_path / "nested" / "holdout.json").read_text())["page_ids"] == ["aa", "bb"]
    assert read_trails(tmp_path / "absent.jsonl") == []


def test_bundle_carries_clusters_and_effective_narratives(tmp_path):
    from personalised_agents.enrich.clusters import Cluster, write_clusters
    from personalised_agents.enrich.intent import IntentRecord, write_intent

    urls = [f"https://docs.example.com/{i}" for i in range(4)]
    corpus = make_corpus(tmp_path, urls)
    ids = [page(u).page_id for u in urls]
    write_clusters([
        Cluster(cluster_id=0, label="Guides", page_ids=tuple(ids[:2]), top_domains=("docs.example.com",), size=2),
        Cluster(cluster_id=1, label="Other", page_ids=tuple(ids[2:]), top_domains=("docs.example.com",), size=2),
    ], corpus / "clusters.json")

    def rec(i, cid, kind="cluster"):
        return IntentRecord(
            intent_id=str(i) * 64, kind=kind, cluster_id=cid, label="L", active=True, since="2026-06",
            stage="exploring", narrative=f"Narrative {i} [tag {i}].", evidence_tags=(f"tag {i}",),
        )

    write_intent([rec(1, 0), rec(2, 1), rec(3, None, "global")], corpus / "intent.jsonl")
    decisions = tmp_path / "decisions.jsonl"
    append_decision(decisions, Decision(item_id="1" * 64, mode="intent", verdict="keep", ts="t"))
    append_decision(decisions, Decision(item_id="2" * 64, mode="intent", verdict="edit", ts="t", payload={"narrative": "Edited [x]."}))
    append_decision(decisions, Decision(item_id="3" * 64, mode="intent", verdict="keep", ts="t"))

    bundle = load_bundle(corpus, decisions, holdout_fraction=0)
    assert bundle.page_cluster == {ids[0]: 0, ids[1]: 0, ids[2]: 1, ids[3]: 1}
    assert bundle.cluster_labels == {0: "Guides", 1: "Other"}
    assert bundle.cluster_narratives == {0: "Narrative 1.", 1: "Edited."}
    assert bundle.global_narrative == "Narrative 3."


def test_bundle_defaults_without_clusters_or_intent(tmp_path):
    corpus = make_corpus(tmp_path, ["https://docs.example.com/a", "https://docs.example.com/b"])
    bundle = load_bundle(corpus, tmp_path / "decisions.jsonl", holdout_fraction=0)
    assert bundle.page_cluster == {} and bundle.cluster_narratives == {} and bundle.global_narrative is None
