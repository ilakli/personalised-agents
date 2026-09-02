import json

from personalised_agents.curate.store import Decision, append_decision
from personalised_agents.enrich.fetch import PageRecord, write_page
from personalised_agents.enrich.trails import Trail, write_trails
from personalised_agents.synthesize.inputs import (
    is_holdout,
    load_bundle,
    page_item_id,
    read_trails,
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
    write_trails(
        [Trail("chrome-0001", "chrome", "a", "b", ({"url": urls[0], "title": "T", "visited_at": "a"},))],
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


def test_page_vetoes_are_excluded_from_everything(tmp_path):
    urls = [f"https://docs.example.com/{i}" for i in range(5)]
    corpus = make_corpus(tmp_path, urls)
    decisions = tmp_path / "decisions.jsonl"
    append_decision(decisions, Decision(
        item_id=page_item_id(urls[0]), mode="pages", verdict="veto",
        ts="2026-09-01T00:00:00+00:00",
    ))
    bundle = load_bundle(corpus, decisions, holdout_fraction=0)
    assert urls[0] not in {p.url for p in bundle.pages}
    assert len(bundle.pages) == 4


def test_bundle_carries_profile_and_trails(tmp_path):
    corpus = make_corpus(tmp_path, ["https://docs.example.com/a"])
    bundle = load_bundle(corpus, tmp_path / "none.jsonl", holdout_fraction=0)
    assert bundle.profile.startswith("# Browsing profile")
    assert len(bundle.trails) == 1


def test_write_holdout_and_read_trails(tmp_path):
    write_holdout(("aa", "bb"), tmp_path / "nested" / "holdout.json")
    assert json.loads((tmp_path / "nested" / "holdout.json").read_text())["page_ids"] == ["aa", "bb"]
    assert read_trails(tmp_path / "absent.jsonl") == []
