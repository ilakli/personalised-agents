import json
from dataclasses import replace
from datetime import datetime, timezone

import pytest

from personalised_agents.config import SynthesizeConfig
from personalised_agents.enrich.fetch import PageRecord
from personalised_agents.extract.records import HistoryRecord
from personalised_agents.synthesize.inputs import CorpusBundle, snapshot_month
from personalised_agents.synthesize.prompts import (
    SHAPE_RULE,
    STYLE_RULE,
    TYPES,
    build_requests,
    mix_counts,
    parse_example,
    topic_groups,
    topic_narratives,
)


def page(i):
    return PageRecord(
        url=f"https://docs.example.com/{i}", title=f"Guide {i}", domain="docs.example.com",
        text="body " * 200, status="ok", fetched_at="2026-09-01T00:00:00+00:00",
        visit_count=1, total_dwell_seconds=60, score=100 - i, summary=f"About guide {i}.",
    )


PAGES = tuple(page(i) for i in range(10))
TRAILS = (
    {"session_id": "a", "pages": [{"url": PAGES[0].url, "title": "Trail in guides"},
                                  {"url": PAGES[1].url, "title": "More guides"}]},
    {"session_id": "b", "pages": [{"url": PAGES[7].url, "title": "Trail elsewhere"},
                                  {"url": PAGES[8].url, "title": "Still elsewhere"}]},
)
BUNDLE = CorpusBundle(
    pages=PAGES, holdout_ids=(), profile="# Browsing profile\n", trails=TRAILS,
    page_cluster={p.page_id: (0 if i < 5 else 1) for i, p in enumerate(PAGES)},
    cluster_labels={0: "Guides", 1: "Other"},
    cluster_narratives={0: "You keep returning to guides.", 1: "You browse other things."},
    global_narrative="Right now you are exploring guides.",
)
SNAPSHOT = "August 2026"


def content(request):
    return request["params"]["messages"][0]["content"]


def build(counts, bundle=BUNDLE, seed=7):
    return build_requests(bundle, counts, model="m", seed=seed, snapshot=SNAPSHOT)


def test_mix_counts_follow_config():
    assert mix_counts(100, SynthesizeConfig()) == {"advice": 40, "decision": 40, "honesty": 10, "restraint": 10}
    assert TYPES == ("advice", "decision", "honesty", "restraint")


def test_requests_are_deterministic_and_mapped():
    counts = {"advice": 3, "decision": 3, "honesty": 2, "restraint": 2}
    r1, g1, n1 = build(counts)
    r2, g2, n2 = build(counts)
    assert [content(r) for r in r1] == [content(r) for r in r2] and g1 == g2 and n1 == n2
    assert [r["custom_id"] for r in r1][:2] == ["advice-00000", "advice-00001"]
    assert len(r1) == 10


def test_advice_and_decision_draw_pages_from_one_topic():
    requests, grounding, narratives = build({"advice": 8, "decision": 8})
    for request in requests:
        ids = grounding[request["custom_id"]]
        clusters = {BUNDLE.page_cluster[i] for i in ids}
        assert len(ids) == 3 and len(clusters) == 1
        [cid] = clusters
        assert narratives[request["custom_id"]] == topic_narratives(BUNDLE, cid)
        other = BUNDLE.cluster_narratives[1 - cid]
        assert other not in content(request)


def test_advice_trails_come_from_the_same_topic():
    requests, grounding, _ = build({"advice": 8})
    for request in requests:
        cid = BUNDLE.page_cluster[grounding[request["custom_id"]][0]]
        text = content(request)
        if cid == 0:
            assert "Trail in guides" in text and "Trail elsewhere" not in text
        else:
            assert "Trail elsewhere" in text and "Trail in guides" not in text


def test_every_grounded_prompt_carries_the_no_clock_rule():
    requests, _, _ = build({"advice": 2, "decision": 2})
    for request in requests:
        text = content(request)
        assert "ends in August 2026" in text
        assert 'never says "recently"' in text
        assert "never presents these pages as everything" in text
        assert "ONLY a JSON object" in text and "ONLY facts present in the records" in text
        assert "ONE situating clause" in text


def test_honesty_declines_with_notes_and_no_pages():
    requests, grounding, narratives = build({"honesty": 4})
    for request in requests:
        assert grounding[request["custom_id"]] == ()
        text = content(request)
        assert "cannot see their browsing" in text and "browser history" in text
        assert "ends in August 2026" in text
        for note in narratives[request["custom_id"]]:
            assert note in text


def test_restraint_has_nothing_personal():
    requests, grounding, narratives = build({"restraint": 4})
    for request in requests:
        text = content(request)
        assert grounding[request["custom_id"]] == () and narratives[request["custom_id"]] == ()
        assert "says nothing" in text and "does not depend on who is asking" in text
        assert "Guide 0" not in text and "returning to guides" not in text


def test_topics_are_weighted_by_training_pages_and_small_topics_give_fewer_pages():
    pages = PAGES[:6]
    bundle = CorpusBundle(
        pages=pages, holdout_ids=(), profile="", trails=(),
        page_cluster={**{p.page_id: 0 for p in pages[:5]}, pages[5].page_id: 1, "held-out-only": 2},
        cluster_labels={0: "Guides", 1: "Tiny", 2: "AllHeldOut"},
    )
    assert set(topic_groups(bundle)) == {0, 1}
    requests, grounding, _ = build({"decision": 60}, bundle=bundle)
    sizes = {len(ids) for ids in grounding.values()}
    assert sizes == {1, 3}
    assert not any("AllHeldOut" in content(r) for r in requests)


def test_pages_outside_every_cluster_form_one_topic():
    bundle = CorpusBundle(pages=PAGES, holdout_ids=(), profile="", trails=())
    assert list(topic_groups(bundle)) == [None]
    requests, grounding, narratives = build({"advice": 2, "honesty": 1}, bundle=bundle)
    assert all(len(grounding[r["custom_id"]]) == 3 for r in requests if r["custom_id"].startswith("advice"))
    assert "their interests" in content(requests[0])


def test_snapshot_month_is_the_latest_visit():
    def record(*days):
        times = tuple(datetime(2026, m, d, tzinfo=timezone.utc) for m, d in days)
        return HistoryRecord(url="https://docs.example.com/x", title="x", browser="chrome",
                             visit_times=times, session_ids=("s",) * len(times),
                             dwell_seconds=(1,) * len(times))
    assert snapshot_month([record((5, 1)), record((8, 31), (3, 2))]) == "August 2026"
    assert snapshot_month([]) is None


def test_parse_example_accepts_clean_and_fenced_json():
    payload = {"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]}
    assert parse_example(json.dumps(payload)) == payload["messages"]
    assert parse_example("```json\n" + json.dumps(payload) + "\n```") == payload["messages"]


def test_parse_example_rejects_junk():
    for junk in ("not json", '{"nope": 1}', '{"messages": "x"}'):
        with pytest.raises(ValueError):
            parse_example(junk)


def test_parse_example_accepts_raw_newlines_inside_strings():
    raw = '{"messages": [{"role": "user", "content": "line one\nline two"}, {"role": "assistant", "content": "a"}]}'
    assert parse_example(raw)[0]["content"] == "line one\nline two"


def test_advice_trails_keep_only_on_topic_titles_capped_at_ten():
    entries = [{"url": PAGES[i].url, "title": f"Visit {n}: guide {i}"}
               for n, i in enumerate([0, 7, 1, 8, 2, 9] + [3, 4] * 8)]
    lonely = {"session_id": "l", "pages": [{"url": PAGES[0].url, "title": "Lonely visit"},
                                           {"url": PAGES[7].url, "title": "Elsewhere"}]}
    bundle = replace(BUNDLE, trails=({"session_id": "m", "pages": entries}, lonely))
    requests, grounding, _ = build({"advice": 8}, bundle=bundle)
    checked = 0
    for request in requests:
        if BUNDLE.page_cluster[grounding[request["custom_id"]][0]] != 0:
            continue
        text = content(request)
        assert "Lonely visit" not in text and "Elsewhere" not in text
        trail = text.split("One real browsing trail of theirs in this area:\n", 1)[1].split("\n\n", 1)[0]
        lines = trail.splitlines()
        assert len(lines) == 10
        assert not any(f"guide {i}" in line for line in lines for i in (7, 8, 9))
        checked += 1
    assert checked


def test_style_reaches_every_example_type_just_before_the_shape_rule():
    counts = {"advice": 1, "decision": 1, "honesty": 1, "restraint": 1}
    requests, _, _ = build_requests(BUNDLE, counts, model="m", seed=7, snapshot="August 2026",
                                    style="- Keep answers short.")
    assert len(requests) == 4
    for request in requests:
        content = request["params"]["messages"][0]["content"]
        rule = STYLE_RULE.format(style="- Keep answers short.")
        assert rule in content and content.index(rule) < content.index(SHAPE_RULE)


def test_no_style_leaves_prompts_unchanged():
    counts = {"advice": 1, "decision": 1, "honesty": 1, "restraint": 1}
    kw = dict(model="m", seed=7, snapshot="August 2026")
    assert build_requests(BUNDLE, counts, **kw) == build_requests(BUNDLE, counts, style=None, **kw)
    assert "How this person likes answers" not in str(build_requests(BUNDLE, counts, **kw)[0])
