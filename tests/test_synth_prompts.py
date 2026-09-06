import json

import pytest

from personalised_agents.config import SynthesizeConfig
from personalised_agents.enrich.fetch import PageRecord
from personalised_agents.synthesize.inputs import CorpusBundle
from personalised_agents.synthesize.prompts import build_requests, mix_counts, parse_example
from personalised_agents.synthesize.prompts import route_narratives


def page(i):
    return PageRecord(
        url=f"https://docs.example.com/{i}", title=f"Guide {i}", domain="docs.example.com",
        text="body " * 200, status="ok", fetched_at="2026-09-01T00:00:00+00:00",
        visit_count=1, total_dwell_seconds=60, score=100 - i, summary=f"About guide {i}.",
    )


BUNDLE = CorpusBundle(
    pages=tuple(page(i) for i in range(10)),
    holdout_ids=(),
    profile="# Browsing profile\n\n## Interests\n- **Guides** — 10 pages\n",
    trails=({"session_id": "s", "pages": [{"url": "https://docs.example.com/0", "title": "Guide 0", "visited_at": "t"}]},),
)


def test_mix_counts_follow_config():
    counts = mix_counts(100, SynthesizeConfig())
    assert counts == {"interest": 30, "recall": 25, "curation": 20, "absorption": 15, "self": 10}


def test_requests_are_deterministic_and_mapped():
    counts = {"interest": 2, "recall": 2, "curation": 1, "absorption": 1}
    r1, g1, _ = build_requests(BUNDLE, counts, model="claude-sonnet-5", page_char_limit=500, seed=7)
    r2, g2, _ = build_requests(BUNDLE, counts, model="claude-sonnet-5", page_char_limit=500, seed=7)
    assert [r["custom_id"] for r in r1] == [r["custom_id"] for r in r2]
    assert g1 == g2
    assert len(r1) == 6
    assert all(g1[r["custom_id"]] for r in r1)  # every request grounded


def test_prompts_carry_grounding_content_and_json_instruction():
    counts = {"interest": 0, "recall": 1, "curation": 0, "absorption": 0}
    [request], grounding, _ = build_requests(BUNDLE, counts, model="claude-sonnet-5", page_char_limit=500, seed=7)
    content = request["params"]["messages"][0]["content"]
    assert "ONLY a JSON object" in content
    gid = grounding[request["custom_id"]][0]
    grounded_page = next(p for p in BUNDLE.pages if p.page_id == gid)
    assert grounded_page.title in content
    assert request["params"]["model"] == "claude-sonnet-5"


def test_absorption_truncates_page_text():
    counts = {"interest": 0, "recall": 0, "curation": 0, "absorption": 1}
    [request], _, _ = build_requests(BUNDLE, counts, model="claude-sonnet-5", page_char_limit=50, seed=7)
    content = request["params"]["messages"][0]["content"]
    assert "body " * 40 not in content


def test_parse_example_accepts_clean_and_fenced_json():
    payload = {"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]}
    assert parse_example(json.dumps(payload)) == payload["messages"]
    fenced = "```json\n" + json.dumps(payload) + "\n```"
    assert parse_example(fenced) == payload["messages"]


def test_parse_example_rejects_junk():
    for junk in ("not json", '{"nope": 1}', '{"messages": "x"}'):
        with pytest.raises(ValueError):
            parse_example(junk)


def bundle_with_intent():
    pages = tuple(page(i) for i in range(10))
    page_cluster = {p.page_id: (0 if i < 5 else 1) for i, p in enumerate(pages)}
    return CorpusBundle(
        pages=pages, holdout_ids=(), profile=BUNDLE.profile, trails=BUNDLE.trails,
        page_cluster=page_cluster, cluster_labels={0: "Guides", 1: "Other"},
        cluster_narratives={0: "You keep returning to guides."},
        global_narrative="Right now you are exploring guides.",
    )


def test_route_narratives_only_for_relevant_clusters_plus_global():
    b = bundle_with_intent()
    assert route_narratives(b, [b.pages[0]]) == ("You keep returning to guides.", "Right now you are exploring guides.")
    assert route_narratives(b, [b.pages[7]]) == ("Right now you are exploring guides.",)
    assert route_narratives(BUNDLE, [BUNDLE.pages[0]]) == ()


def test_requests_embed_only_routed_narratives_verbatim_and_situating_rule():
    b = bundle_with_intent()
    counts = {"interest": 0, "recall": 6, "curation": 0, "absorption": 0, "self": 0}
    requests, grounding, narratives = build_requests(b, counts, model="m", page_char_limit=500, seed=7)
    for request in requests:
        content = request["params"]["messages"][0]["content"]
        routed = narratives[request["custom_id"]]
        assert routed == route_narratives(b, [p for p in b.pages if p.page_id in grounding[request["custom_id"]]])
        assert ("About this person" in content) == bool(routed)
        for text in routed:
            assert text in content
        if routed:
            assert "ONE situating clause" in content and "never a recap" in content
        clusters = {b.page_cluster[i] for i in grounding[request["custom_id"]]}
        if 0 not in clusters:
            assert "You keep returning to guides." not in content


def test_self_requests_use_one_narrated_cluster():
    b = bundle_with_intent()
    counts = {"interest": 0, "recall": 0, "curation": 0, "absorption": 0, "self": 3}
    requests, grounding, narratives = build_requests(b, counts, model="m", page_char_limit=500, seed=7)
    assert [r["custom_id"] for r in requests] == ["self-00000", "self-00001", "self-00002"]
    for request in requests:
        ids = grounding[request["custom_id"]]
        assert len(ids) == 2 and all(b.page_cluster[i] == 0 for i in ids)
        content = request["params"]["messages"][0]["content"]
        assert "why do I keep reading about" in content and "Guides" in content
        assert "no square-bracket tags" in content
        assert narratives[request["custom_id"]] == ("You keep returning to guides.", "Right now you are exploring guides.")


def test_self_requests_are_skipped_without_narratives():
    counts = {"interest": 1, "recall": 0, "curation": 0, "absorption": 0, "self": 3}
    requests, _, narratives = build_requests(BUNDLE, counts, model="m", page_char_limit=500, seed=7)
    assert [r["custom_id"] for r in requests] == ["interest-00000"]
    assert narratives["interest-00000"] == ()


def test_absorption_is_reframed_only_when_narratives_are_attached():
    b = bundle_with_intent()
    counts = {"interest": 0, "recall": 0, "curation": 0, "absorption": 4, "self": 0}
    requests, _, narratives = build_requests(b, counts, model="m", page_char_limit=500, seed=7)
    for request in requests:
        content = request["params"]["messages"][0]["content"]
        assert ("given what this person is doing" in content) == bool(narratives[request["custom_id"]])


def test_pre_intent_sampling_is_unchanged_by_self_slot():
    counts_old = {"interest": 2, "recall": 2, "curation": 1, "absorption": 1}
    counts_new = {**counts_old, "self": 2}
    _, g_old, _ = build_requests(BUNDLE, counts_old, model="m", page_char_limit=500, seed=7)
    _, g_new, _ = build_requests(bundle_with_intent(), counts_new, model="m", page_char_limit=500, seed=7)
    assert {k: v for k, v in g_new.items() if not k.startswith("self")} == g_old
